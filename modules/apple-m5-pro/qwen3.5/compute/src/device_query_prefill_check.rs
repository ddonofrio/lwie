use super::*;
use crate::{
    attention_dispatch::PrefillAttention, attention_inputs::KV_SLOT_BYTES,
    decode_workspace::Persistent, native_encoder::RegisterCompile,
};
use std::time::Instant;

const WIDTH: usize = crate::prefill::HALF_FULL_WIDTH;
const CAPACITY: usize = 51_200;
const GUARD: usize = 4;
const ATTENDED: usize = crate::qwen35::LAYERS / 4 - 1;
const PANEL_OFFSET: usize = 160 * 1024 * 1024;
type Ranges = Vec<(Slice, usize)>;
type Snapshot = Vec<(Slice, Vec<u8>)>;

fn advance(slice: Slice, positions: usize) -> Slice {
    Slice {
        byte_offset: slice.byte_offset + positions * KV_SLOT_BYTES,
        ..slice
    }
}

fn capture(model: &mut NativeModel, ranges: &[(Slice, usize)]) -> io::Result<Snapshot> {
    ranges
        .iter()
        .map(|&(slice, size)| {
            Ok((
                slice,
                buffer_bytes(&mut model.buffers, slice, size)?.to_vec(),
            ))
        })
        .collect()
}

fn restore(model: &mut NativeModel, snapshot: &Snapshot) -> io::Result<()> {
    for (slice, bytes) in snapshot {
        buffer_bytes(&mut model.buffers, *slice, bytes.len())?.copy_from_slice(bytes);
    }
    Ok(())
}

fn matches(model: &mut NativeModel, snapshot: &Snapshot) -> io::Result<()> {
    for (slot, (slice, bytes)) in snapshot.iter().enumerate() {
        let current = buffer_bytes(&mut model.buffers, *slice, bytes.len())?;
        assert!(
            current == bytes,
            "device-query proof differed in retained range {slot}"
        );
    }
    Ok(())
}

fn planes(model: &NativeModel, lane: usize) -> (Ranges, Vec<Slice>) {
    let mut recurrent = Vec::new();
    let mut cache = Vec::new();
    for state in model.bindings.workspace.persistent_of(lane).unwrap() {
        match state {
            Persistent::Recurrent { history, state } => recurrent.extend([
                (history.start, history.byte_len),
                (state.start, state.byte_len),
            ]),
            Persistent::Attention { key, value } => cache.extend([key.start, value.start]),
        }
    }
    (recurrent, cache)
}

fn inputs() -> Vec<u32> {
    let path =
        std::env::var_os("LWIE_TEST_DEVICE_Q_IDS").expect("fixed real code prompt token IDs");
    std::fs::read_to_string(path)
        .unwrap()
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|word| word.trim().parse().unwrap())
        .collect()
}

fn configure() -> io::Result<NativeModel> {
    let file = std::fs::File::open(std::env::var_os("LWIE_TEST_GGUF").expect("OmniCoder Q8_0"))?;
    let size = file.metadata()?.len();
    let mut model = NativeModel::load_sequences(std::io::BufReader::new(file), size, CAPACITY, 2)?;
    model.enable_speculation()?;
    model.set_prefill_attention(PrefillAttention::Block);
    model.set_fp16_prefill(true)?;
    assert_eq!(model.pipelines.device_q_setup_attempts, 0);
    model.select(1)?;
    Ok(model)
}

fn load() -> io::Result<NativeModel> {
    let mut model = configure()?;
    assert!(model.prepare_plain_pair()?);
    Ok(model)
}

struct Case {
    first: usize,
    end: usize,
    before: Snapshot,
    historical: Snapshot,
    checked: Ranges,
    cache: Vec<Slice>,
}

impl Case {
    fn new(
        model: &mut NativeModel,
        first: usize,
        len: usize,
        true_history: bool,
    ) -> io::Result<Self> {
        let (mut mutable, cache) = planes(model, 1);
        let output = model.bindings.workspace.output();
        mutable.extend([
            (output.normalized, crate::qwen35::WIDTH as usize * 4),
            (output.logits, VOL_COUNT * 4),
        ]);
        let block = cache
            .iter()
            .map(|&slice| (advance(slice, first), len * KV_SLOT_BYTES));
        mutable.extend(block);
        let mut historical = Vec::new();
        if true_history {
            let prefix: Vec<_> = cache
                .iter()
                .map(|&slice| (slice, first * KV_SLOT_BYTES))
                .collect();
            historical = capture(model, &prefix)?;
        } else {
            for &slice in &cache {
                buffer_bytes(&mut model.buffers, slice, first * KV_SLOT_BYTES)?.fill(0);
            }
        }
        let end = first + len;
        for &slice in &cache {
            buffer_bytes(
                &mut model.buffers,
                advance(slice, end),
                GUARD * KV_SLOT_BYTES,
            )?
            .fill(0xa7);
        }
        let before = capture(model, &mutable)?;
        Ok(Self {
            first,
            end,
            before,
            historical,
            checked: mutable,
            cache,
        })
    }

    fn set(&self, model: &mut NativeModel) -> io::Result<()> {
        restore(model, &self.before)?;
        model.position = self.first;
        Ok(())
    }

    fn verify(&self, model: &mut NativeModel) -> io::Result<()> {
        assert_eq!(model.position_of(0), Some(0));
        assert_eq!(model.position_of(1), Some(self.end));
        if self.historical.is_empty() {
            for &slice in &self.cache {
                assert!(
                    buffer_bytes(&mut model.buffers, slice, self.first * KV_SLOT_BYTES)?
                        .iter()
                        .all(|&b| b == 0)
                );
            }
        } else {
            matches(model, &self.historical)?;
        }
        for &slice in &self.cache {
            assert!(buffer_bytes(
                &mut model.buffers,
                advance(slice, self.end),
                GUARD * KV_SLOT_BYTES
            )?
            .iter()
            .all(|&b| b == 0xa7));
        }
        Ok(())
    }
}

const VOL_COUNT: usize = crate::qwen35::VOCABULARY as usize;

fn assert_scores(model: &mut NativeModel, token: u32) -> io::Result<()> {
    let output = model.bindings.workspace.output();
    let scores = buffer_bytes(&mut model.buffers, output.logits, VOL_COUNT * 4)?;
    let scores: Vec<_> = scores
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    assert!(scores[token as usize].is_finite());
    assert_eq!(crate::output::reference_greedy(&scores), Some(token));
    Ok(())
}

fn compare_arm(
    model: &mut NativeModel,
    case: &Case,
    prompt: &[u32],
    enabled: bool,
    expected: usize,
    baseline: Option<&(u32, Snapshot)>,
) -> io::Result<(u32, Snapshot)> {
    case.set(model)?;
    let previous = hybrid::DEVICE_Q_TEST.replace((enabled, 0));
    hybrid::DEVICE_Q_TRACE.with_borrow_mut(|trace| *trace = Some(Vec::new()));
    let compiled = model.pipelines.device_q_setup_attempts;
    let handles = model.handles.clone();
    let memory = model.metal_allocated_bytes();
    let started = Instant::now();
    let token = model.greedy(prompt)?;
    let elapsed = started.elapsed().as_secs_f64() * 1e3;
    let trace = hybrid::DEVICE_Q_TRACE.with_borrow_mut(|trace| trace.take().unwrap());
    assert_eq!(trace.len(), expected);
    assert_eq!(hybrid::DEVICE_Q_TEST.replace(previous).1, expected);
    let blocked = model.blocked_prefill.as_ref().unwrap();
    assert!(trace
        .iter()
        .all(|(first, slice)| *first as usize == case.first
            && slice.byte_offset == PANEL_OFFSET
            && slice.buffer == blocked.slot
            && model.handles[slice.buffer] == blocked._buffer.as_ref().unwrap().0));
    assert_eq!(model.pipelines.device_q_setup_attempts, compiled);
    assert!(model.prepared_pair.is_some());
    assert_eq!(model.handles, handles);
    assert_eq!(model.metal_allocated_bytes(), memory);
    case.verify(model)?;
    assert_scores(model, token)?;
    if let Some((id, exact)) = baseline {
        assert_eq!(token, *id);
        matches(model, exact)?;
    }
    eprintln!("DEVICE_Q_NATIVE first={} rows={} eligible={} token={} elapsed_ms={elapsed:.3} allocated={memory} attempts={compiled}",
              case.first, prompt.len(), expected, token);
    Ok((token, capture(model, &case.checked)?))
}

#[test]
#[ignore = "loads pinned OmniCoder and needs exclusive Metal access"]
fn device_query_prefill_ready_shapes_preserve_exact_plain_pair_state() -> io::Result<()> {
    let ids = inputs();
    assert!(ids.len() >= 50_000);
    let mut model = configure()?;
    assert!(model.pipelines.supports_prefill_registers());
    let prompt = &ids[..2 * WIDTH + 1];
    let original = model.greedy(prompt)?;
    assert_eq!(model.pipelines.device_q_setup_attempts, 0);
    assert_eq!(hybrid::DEVICE_Q_TEST.get().1, 0);
    model.reset()?;
    assert!(model.prepare_plain_pair()?);
    assert!(model.pipelines.supports_prefill_device_q());
    let initial_attempts = model.pipelines.device_q_setup_attempts;
    assert_eq!(initial_attempts, 1);
    assert!(model.prepare_plain_pair()?);
    model.set_fp16_prefill(true)?;
    assert_eq!(model.pipelines.device_q_setup_attempts, initial_attempts);
    assert_eq!(model.greedy(prompt)?, original);
    assert_eq!(hybrid::DEVICE_Q_TEST.replace((true, 0)).1, ATTENDED);
    model.reset()?;

    #[cfg(feature = "sampling")]
    {
        model.set_sampling(Some(crate::sample::Params::recommended(10)))?;
        assert!(!model.prepare_plain_pair()?);
        let sampled = model.greedy(prompt)?;
        assert_eq!(hybrid::DEVICE_Q_TEST.get().1, 0);
        assert_eq!(model.pipelines.device_q_setup_attempts, initial_attempts);
        model.reset()?;
        model.set_sampling(Some(crate::sample::Params::recommended(10)))?;
        let selection = hybrid::DEVICE_Q_TEST.replace((false, 0));
        assert_eq!(model.greedy(prompt)?, sampled);
        hybrid::DEVICE_Q_TEST.set(selection);
        model.reset()?;
        model.set_sampling(None)?;
    }

    let (mut idle, idle_cache) = planes(&model, 0);
    idle.extend(
        idle_cache
            .iter()
            .map(|&slice| (slice, GUARD * KV_SLOT_BYTES)),
    );
    idle.extend(
        idle_cache
            .iter()
            .map(|&slice| (advance(slice, CAPACITY - GUARD), GUARD * KV_SLOT_BYTES)),
    );
    let idle = capture(&mut model, &idle)?;

    let len = WIDTH + 1;
    let zero = Case::new(&mut model, 0, len, true)?;
    compare_arm(&mut model, &zero, &ids[..len], true, 0, None)?;
    model.reset()?;
    model.greedy(&ids[..WIDTH])?;
    let early = Case::new(&mut model, WIDTH, len, true)?;
    let early_prompt = &ids[WIDTH..WIDTH + len];
    let oracle = compare_arm(&mut model, &early, early_prompt, false, 0, None)?;
    compare_arm(
        &mut model,
        &early,
        early_prompt,
        true,
        ATTENDED,
        Some(&oracle),
    )?;
    compare_arm(
        &mut model,
        &early,
        early_prompt,
        true,
        ATTENDED,
        Some(&oracle),
    )?;

    for mode in [
        RegisterCompile::WrongMap,
        RegisterCompile::LibraryUnavailable,
    ] {
        let before = model.metal_allocated_bytes();
        let attempts = model.pipelines.device_q_setup_attempts;
        model.pipelines.set_device_q_compile(mode);
        model.reset()?;
        assert!(model.prepare_plain_pair()?);
        assert!(model.pipelines.supports_prefill_registers());
        assert!(!model.pipelines.supports_prefill_device_q());
        assert_eq!(model.pipelines.device_q_setup_attempts, attempts + 1);
        assert!(model.prepare_plain_pair()?);
        assert_eq!(model.pipelines.device_q_setup_attempts, attempts + 1);
        eprintln!(
            "DEVICE_Q_FALLBACK allocated_before={before} allocated_after={}",
            model.metal_allocated_bytes()
        );
        compare_arm(&mut model, &early, early_prompt, true, 0, Some(&oracle))?;
    }
    model
        .pipelines
        .set_device_q_compile(RegisterCompile::Normal);
    model.reset()?;
    assert!(model.prepare_plain_pair()?);
    assert!(model.pipelines.supports_prefill_device_q());
    let original_range = early_prompt;

    model.set_prefill_attention(PrefillAttention::Query);
    let query = compare_arm(&mut model, &early, original_range, false, 0, None)?;
    compare_arm(&mut model, &early, original_range, true, 0, Some(&query))?;
    model.set_prefill_attention(PrefillAttention::Block);

    early.set(&mut model)?;
    let tail = Case::new(&mut model, WIDTH, WIDTH, true)?;
    let tail_ids = &ids[WIDTH..2 * WIDTH];
    let fallback = compare_arm(&mut model, &tail, tail_ids, false, 0, None)?;
    compare_arm(&mut model, &tail, tail_ids, true, 0, Some(&fallback))?;
    drop((tail, fallback, early, oracle, query));

    model.reset()?;
    let first = 47_104;
    let late = Case::new(&mut model, first, len, false)?;
    let late_ids = &ids[first..first + len];
    let reference = compare_arm(&mut model, &late, late_ids, false, 0, None)?;
    compare_arm(
        &mut model,
        &late,
        late_ids,
        true,
        ATTENDED,
        Some(&reference),
    )?;
    matches(&mut model, &idle)?;
    Ok(())
}

#[test]
#[ignore = "loads OmniCoder and ingests two real 50k native prompts under the machine guard"]
fn device_query_prefill_real_50k_membership_and_final_bits() -> io::Result<()> {
    let ids = inputs();
    let mut model = load()?;
    assert!(model.pipelines.supports_prefill_device_q());
    let size = 50_000;
    let (mut final_ranges, cache) = planes(&model, 1);
    let output = model.bindings.workspace.output();
    final_ranges.extend([
        (output.normalized, crate::qwen35::WIDTH as usize * 4),
        (output.logits, VOL_COUNT * 4),
    ]);
    final_ranges.extend(cache.iter().map(|&slice| (slice, size * KV_SLOT_BYTES)));
    let (mut idle, idle_cache) = planes(&model, 0);
    idle.extend(
        idle_cache
            .iter()
            .map(|&slice| (slice, GUARD * KV_SLOT_BYTES)),
    );
    let idle = capture(&mut model, &idle)?;
    let selection = hybrid::DEVICE_Q_TEST.replace((false, 0));
    let handles = model.handles.clone();
    let memory = model.metal_allocated_bytes();
    let ready = model.pipelines.device_q_setup_attempts;
    let baseline = model.greedy(&ids[..size])?;
    assert_scores(&mut model, baseline)?;
    assert_eq!(model.position_of(1), Some(size));
    let exact = capture(&mut model, &final_ranges)?;
    model.reset()?;
    hybrid::DEVICE_Q_TEST.set((true, 0));
    hybrid::DEVICE_Q_TRACE.with_borrow_mut(|t| *t = Some(Vec::new()));
    let got = model.greedy(&ids[..size])?;
    assert_eq!(model.position_of(1), Some(size));
    assert_eq!(model.position_of(0), Some(0));
    assert_eq!(baseline, got);
    assert_scores(&mut model, got)?;
    matches(&mut model, &exact)?;
    matches(&mut model, &idle)?;
    let trace = hybrid::DEVICE_Q_TRACE.with_borrow_mut(|t| t.take().unwrap());
    assert_eq!(hybrid::DEVICE_Q_TEST.replace(selection).1, 23 * ATTENDED);
    assert_eq!(trace.len(), 23 * ATTENDED);
    let blocked = model.blocked_prefill.as_ref().unwrap();
    for (&first, group) in (2048_u32..=47_104)
        .step_by(WIDTH)
        .collect::<Vec<_>>()
        .iter()
        .zip(trace.chunks(ATTENDED))
    {
        assert!(group.iter().all(|(start, slice)| *start == first
            && slice.byte_offset == PANEL_OFFSET
            && slice.buffer == blocked.slot
            && model.handles[slice.buffer] == blocked._buffer.as_ref().unwrap().0));
    }
    assert_eq!(model.pipelines.device_q_setup_attempts, ready);
    assert_eq!(model.handles, handles);
    assert_eq!(model.metal_allocated_bytes(), memory);
    assert!(model.prepared_pair.is_some());
    eprintln!(
        "DEVICE_Q_50K first={baseline} eligible={} exact_bytes={} allocated={memory}",
        trace.len(),
        exact.iter().map(|(_, bytes)| bytes.len()).sum::<usize>()
    );
    Ok(())
}

use super::*;
use crate::{
    attention_dispatch::PrefillAttention, attention_inputs::KV_SLOT_BYTES,
    decode_workspace::Persistent, sample::Params,
};
use std::{
    env,
    fs::{self, File},
    io::BufReader,
};

const INPUTS: usize = 4944;
const CONTINUE: usize = 8;
const CARRY: usize = 17;
const SAMPLE: usize = 2081;

struct Image {
    histories: [Vec<u32>; 2],
    spans: Vec<Vec<u8>>,
}
fn check_state(
    model: &NativeModel,
    positions: [usize; 2],
    compare: Option<&Image>,
) -> io::Result<Image> {
    let mut image = Image {
        histories: [vec![], vec![]],
        spans: vec![],
    };
    let mut at = 0;
    for (lane, used) in positions.into_iter().enumerate() {
        assert_eq!(model.position_of(lane), Some(used));
        let history = model.d52_history(lane);
        if let Some(other) = compare {
            assert_eq!(history, other.histories[lane]);
        } else {
            image.histories[lane] = history.to_vec();
        }
        for r in *model.bindings.workspace.persistent_of(lane).unwrap() {
            let regions = match r {
                Persistent::Attention { key, value } => {
                    [(key, used * KV_SLOT_BYTES), (value, used * KV_SLOT_BYTES)]
                }
                Persistent::Recurrent { history, state } => {
                    [(history, history.byte_len), (state, state.byte_len)]
                }
            };
            for (r, bytes) in regions {
                assert!(bytes <= r.byte_len && r.start.byte_offset.checked_add(bytes).is_some());
                let ptr = unsafe {
                    lwie_metal_buffer_range(
                        model.handles[r.start.buffer],
                        r.start.byte_offset,
                        bytes,
                    )
                };
                assert!(!ptr.is_null());
                let actual = unsafe { slice::from_raw_parts(ptr, bytes) };
                if let Some(other) = compare {
                    assert!(
                        actual == other.spans[at],
                        "recurrent inputs changed live lane {lane} range {at}"
                    );
                } else {
                    image.spans.push(actual.to_vec());
                }
                at += 1;
            }
        }
    }
    assert_eq!(at, 128);
    Ok(image)
}

fn fixture(env_name: &str) -> io::Result<Vec<u32>> {
    let content = fs::read_to_string(env::var_os(env_name).unwrap())?;
    let ids: Vec<_> = content
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .take(INPUTS)
        .map(|p| p.trim().parse().unwrap())
        .collect();
    assert_eq!(ids.len(), INPUTS);
    Ok(ids)
}
fn reset_pair(model: &mut NativeModel) -> io::Result<()> {
    for lane in 0..2 {
        model.select(lane)?;
        model.reset()?;
    }
    Ok(())
}
fn exact_pair(
    model: &mut NativeModel,
    ids: &[Vec<u32>; 2],
    eos: u32,
    mut inspect: impl FnMut(&NativeModel, usize) -> io::Result<()>,
) -> io::Result<[Vec<u32>; 2]> {
    let mut out = [vec![], vec![]];
    for lane in 0..2 {
        model.select(lane)?;
        assert_eq!(model.position(), 0);
        let at = if lane == 0 { 0 } else { CARRY };
        if at != 0 {
            model.greedy(&ids[lane][..at])?;
        }
        out[lane].push(model.greedy(&ids[lane][at..])?);
    }
    inspect(model, 1)?;
    for i in 1..CONTINUE {
        let l = [(0, out[0][i - 1]), (1, out[1][i - 1])];
        assert!(!l
            .iter()
            .any(|&(_, id)| crate::qwen35::ends_generation(id, eos)));
        let hits = model.step_sequences(&l)?;
        for lane in 0..2 {
            out[lane].push(hits[lane]);
        }
        if i == 1 {
            inspect(model, 2)?;
        }
    }
    Ok(out)
}

fn mixed_and_reset(model: &mut NativeModel, prompts: &[Vec<u32>; 2], eos: u32) -> io::Result<()> {
    let mut baseline: Option<([Vec<u32>; 2], Image, u32)> = None;
    for enabled in [false, true] {
        reset_pair(model)?;
        model.select(0)?;
        hybrid::RECURRENT_INPUTS.set((enabled, 0));
        let aborted = model.greedy(&prompts[0][..SAMPLE])?;
        assert_eq!(model.position(), SAMPLE);
        let abandoned_routes = hybrid::RECURRENT_INPUTS.get().1;
        assert_eq!(abandoned_routes, if enabled { 24 } else { 0 });
        model.reset()?;
        hybrid::RECURRENT_INPUTS.set((enabled, 0));
        let _visible_prefix_id = model.greedy(&prompts[0][..16])?;
        let mut out = [vec![model.greedy(&prompts[0][16..16 + SAMPLE])?], vec![]];
        model.select(1)?;
        out[1].push(model.greedy(&prompts[1][..96])?);
        assert!(out
            .iter()
            .all(|l| !crate::qwen35::ends_generation(l[0], eos)));
        let next = model.step_sequences(&[(0, out[0][0]), (1, out[1][0])])?;
        for lane in 0..2 {
            out[lane].push(next[lane]);
        }
        let current = [16 + SAMPLE + 1, 97];
        assert_eq!(
            hybrid::RECURRENT_INPUTS.get().1,
            if enabled { 24 } else { 0 }
        );
        if let Some((ids, state, first)) = &baseline {
            assert_eq!(aborted, *first);
            assert_eq!(&out, ids);
            check_state(model, current, Some(state))?;
        } else {
            baseline = Some((out, check_state(model, current, None)?, aborted));
        }
        println!("RECURRENT_INPUTS_MIXED_RESET enabled={enabled} initially_abandoned_id={aborted} carry=16 positions={current:?}");
    }
    reset_pair(model)?;
    model.select(0)
}

fn check_other_modes(model: &mut NativeModel, ids: &[u32], eos: u32) -> io::Result<()> {
    use crate::native_model::mtp::{
        generate_mtp, prefill_with_head_as, CatchUp, MtpHead, PrefillHead,
    };
    model.select(0)?;
    for (mode, attention, sampling) in [
        ("query", PrefillAttention::Query, None),
        (
            "sample",
            PrefillAttention::auto(),
            Some(Params::recommended(10)),
        ),
    ] {
        model.set_prefill_attention(attention);
        model.set_sampling(sampling)?;
        let mut baseline: Option<(Vec<u32>, Image)> = None;
        for toggled in [false, true] {
            model.reset()?;
            hybrid::RECURRENT_INPUTS.set((toggled, 0));
            let out = model.greedy(&ids[..SAMPLE])?;
            let mut ids = vec![out];
            if !crate::qwen35::ends_generation(out, eos) {
                ids.push(model.greedy(&[out])?);
            }
            assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
            let current = [model.position(), 0];
            if let Some((prior, state)) = &baseline {
                assert_eq!(&ids, prior);
                check_state(model, current, Some(state))?;
            } else {
                baseline = Some((ids, check_state(model, current, None)?));
            }
        }
        println!(
            "RECURRENT_INPUTS_MODE {mode} original_route=true ids={:?}",
            baseline.unwrap().0
        );
    }
    model.set_prefill_attention(PrefillAttention::auto());
    model.set_sampling(None)?;
    model.reset()?;
    let mut head = MtpHead::load(model, env::var_os("LWIE_MTP_GGUF").unwrap())?;
    head.set_variants(&["high:131072".parse().unwrap()])?;
    for (tag, mode) in [
        ("mtp-empty", PrefillHead::Empty),
        ("mtp-feed", PrefillHead::Feed),
    ] {
        let mut baseline: Option<(Vec<u32>, Image)> = None;
        for toggled in [false, true] {
            model.reset()?;
            hybrid::RECURRENT_INPUTS.set((toggled, 0));
            if matches!(mode, PrefillHead::Empty) {
                assert!(model.prepared_pair.is_some());
            }
            let out = prefill_with_head_as(model, &mut head, &ids[..SAMPLE], mode)?;
            assert_eq!(model.position(), SAMPLE);
            let output =
                generate_mtp(model, &mut head, &ids[..SAMPLE], out, 4, eos, CatchUp::Lazy)?.0;
            assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
            let current = [model.position(), 0];
            if let Some((prior, state)) = &baseline {
                assert_eq!(&output, prior);
                check_state(model, current, Some(state))?;
            } else {
                baseline = Some((output, check_state(model, current, None)?));
            }
        }
        println!(
            "RECURRENT_INPUTS_MODE {tag} original_route=true ids={:?}",
            baseline.unwrap().0
        );
    }
    Ok(())
}

#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn full_recurrent_inputs_preserve_prefill_and_continuation() -> io::Result<()> {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0"))?;
    let len = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let eos = crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, len)?)?.eos();
    let mut model = NativeModel::load_sequences(reader, len, 51_200, 2)?;
    assert!(model.pipelines.recurrent_inputs_handle().is_null());
    model.enable_speculation()?;
    model.set_sampling(None)?;
    model.set_fp16_prefill(true)?;
    assert!(model.pipelines.recurrent_inputs_handle().is_null());
    let prompts = [
        fixture("LWIE_TEST_RECURRENT_INPUT_A")?,
        fixture("LWIE_TEST_RECURRENT_INPUT_B")?,
    ];
    hybrid::RECURRENT_INPUTS.set((true, 0));
    let unprepared = exact_pair(&mut model, &prompts, eos, |_, _| Ok(()))?;
    assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
    assert!(model.pipelines.recurrent_inputs_handle().is_null());
    reset_pair(&mut model)?;
    model.set_prefill_attention(PrefillAttention::Query);
    assert!(model.prepare_plain_pair()?);
    assert!(model.pipelines.recurrent_inputs_handle().is_null());
    let ready_bytes = model.metal_allocated_bytes();
    let ready_handles = model.handles.clone();
    model.set_prefill_attention(PrefillAttention::auto());
    let setup_start = std::time::Instant::now();
    assert!(model.prepare_plain_pair()?);
    let setup_elapsed = setup_start.elapsed();
    let with_owner = model.metal_allocated_bytes();
    let owner = model.pipelines.recurrent_inputs_handle();
    assert!(
        !owner.is_null(),
        "expected the pre-ready recurrent input pipeline on this M5 Pro"
    );
    assert_eq!(model.handles, ready_handles);
    assert_eq!([model.position_of(0), model.position_of(1)], [Some(0); 2]);
    println!("RECURRENT_INPUTS_READY cache_status=preflighted owner_only_prepare_ns={} metal_before={ready_bytes} metal_after={with_owner}",
        setup_elapsed.as_nanos());
    model.set_fp16_prefill(true)?;
    assert!(model.prepare_plain_pair()?);
    assert_eq!(model.pipelines.recurrent_inputs_handle(), owner);

    let stable = model.metal_allocated_bytes();
    let handles = model.handles.clone();
    let used = [INPUTS + CONTINUE - 1; 2];
    hybrid::RECURRENT_INPUTS.set((false, 0));
    let mut checkpoints = Vec::with_capacity(2);
    let expected = exact_pair(&mut model, &prompts, eos, |model, ordinal| {
        checkpoints.push(check_state(model, [INPUTS + ordinal - 1; 2], None)?);
        Ok(())
    })?;
    assert_eq!(unprepared, expected);
    assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
    let state = check_state(&model, used, None)?;
    reset_pair(&mut model)?;
    hybrid::RECURRENT_INPUTS.set((true, 0));
    hybrid::RECURRENT_WEIGHT_FILLS.set([0, 0]);
    assert_eq!(
        exact_pair(&mut model, &prompts, eos, |model, ordinal| {
            check_state(
                model,
                [INPUTS + ordinal - 1; 2],
                Some(&checkpoints[ordinal - 1]),
            )?;
            Ok(())
        })?,
        expected
    );
    drop(checkpoints);
    assert_eq!(
        hybrid::RECURRENT_INPUTS.get().1,
        96,
        "four actual full blocks with 24 recurrent layers"
    );
    check_state(&model, used, Some(&state))?;
    assert_eq!(model.metal_allocated_bytes(), stable);
    assert_eq!(model.handles, handles);
    assert_eq!(model.pipelines.recurrent_inputs_handle(), owner);
    println!("RECURRENT_INPUTS_NATIVE routes=96 outputs=16 live_ranges=128 metal_bytes={stable}");

    assert_eq!(hybrid::RECURRENT_WEIGHT_FILLS.get(), [92, 4]);
    println!("P94_WITNESS dense=92 dictionary=4 fill_bytes=67108864");

    for owner in [false, true] {
        reset_pair(&mut model)?;
        hybrid::RECURRENT_INPUTS.set((owner, 0));
        hybrid::FIRST_RECURRENT_DICTIONARY.set((false, 0));
        hybrid::RECURRENT_WEIGHT_FILLS.set([0, 0]);
        assert_eq!(
            exact_pair(&mut model, &prompts, eos, |_, _| Ok(()))?,
            expected
        );
        check_state(&model, used, Some(&state))?;
        assert_eq!(
            hybrid::RECURRENT_WEIGHT_FILLS.get(),
            if owner { [96, 0] } else { [0, 0] }
        );
    }
    hybrid::FIRST_RECURRENT_DICTIONARY.set((true, 0));
    println!("P94_WITNESS dense_control=96 dictionary=0 fill_bytes=67108864");

    reset_pair(&mut model)?;
    let pipeline = model.pipelines.exchange_recurrent_inputs(None);
    assert!(pipeline.is_some());
    hybrid::RECURRENT_INPUTS.set((true, 0));
    assert_eq!(
        exact_pair(&mut model, &prompts, eos, |_, _| Ok(()))?,
        expected
    );
    assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
    check_state(&model, used, Some(&state))?;
    assert!(model
        .pipelines
        .exchange_recurrent_inputs(pipeline)
        .is_none());
    assert_eq!(model.metal_allocated_bytes(), stable);

    mixed_and_reset(&mut model, &prompts, eos)?;
    let inputs = [&prompts[0][..SAMPLE], &prompts[1][..SAMPLE]];
    let mut lookup_baseline = None;
    for enabled in [false, true] {
        assert!(model.prepared_pair.is_some());
        hybrid::RECURRENT_INPUTS.set((enabled, 0));
        let out = sequences::generate_speculative(&mut model, &inputs, &[2, 2], eos, None)?;
        assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
        let ids: Vec<_> = out
            .joint
            .sequences
            .into_iter()
            .map(|lane| lane.output)
            .collect();
        assert_eq!(ids.iter().map(Vec::len).sum::<usize>(), 4);
        let positions = [0, 1].map(|lane| model.position_of(lane).unwrap());
        if let Some((expected, state)) = &lookup_baseline {
            assert_eq!(&ids, expected);
            check_state(&model, positions, Some(state))?;
        } else {
            lookup_baseline = Some((ids, check_state(&model, positions, None)?));
        }
    }
    println!("RECURRENT_INPUTS_LOOKUP reused_prepared_pair=true routes=0 ids=4 exact=true");
    drop(lookup_baseline);
    reset_pair(&mut model)?;

    model.set_fp16_prefill(false)?;
    model.set_fp16_prefill(true)?;
    env::set_var("LWIE_TEST_DISJOINT_PREFILL", "1");
    let disjoint = (|| {
        assert!(model.prepare_plain_pair()?);
        assert!(model.prepared_pair.is_some());
        assert!(!model
            .blocked_prefill
            .as_ref()
            .unwrap()
            .plan
            .has_recurrent_source());
        hybrid::RECURRENT_INPUTS.set((true, 0));
        let output = exact_pair(&mut model, &prompts, eos, |_, _| Ok(()))?;
        assert_eq!(hybrid::RECURRENT_INPUTS.get().1, 0);
        assert_eq!(output, expected);
        check_state(&model, used, Some(&state))?;
        println!("RECURRENT_INPUTS_DISJOINT prepared=true routes=0 outputs=16 live_ranges=128");
        reset_pair(&mut model)
    })();
    env::remove_var("LWIE_TEST_DISJOINT_PREFILL");
    disjoint?;
    drop(state);
    model.set_fp16_prefill(false)?;
    model.set_fp16_prefill(true)?;
    assert!(model.prepare_plain_pair()?);
    check_other_modes(&mut model, &prompts[0], eos)
}

#[cfg(feature = "kv-fp16")]
pub(super) use coexist::{coexist_copy, coexist_handle, coexist_record};

#[cfg(feature = "kv-fp16")]
mod coexist {
    use super::*;
    use crate::metal::{Encoder, Kernel};
    use std::cell::RefCell;

    const FULL: usize = 2048;
    const GUARD: usize = 256;
    const HIDDEN_BYTES: usize = FULL * 4096 * 4;
    const RING_BYTES: usize = 3 * 8192 * 4;
    const STATE_BYTES: usize = 4096 * 128 * 4;
    const RECURRENT: [usize; 3] = [RING_BYTES, STATE_BYTES, HIDDEN_BYTES];
    const ATTENTION: [usize; 3] = [FULL * KV_SLOT_BYTES, FULL * KV_SLOT_BYTES, HIDDEN_BYTES];

    const fn block(sizes: [usize; 3]) -> usize {
        sizes[0] + sizes[1] + sizes[2] + 3 * GUARD
    }

    const LANE: usize = block(RECURRENT) + block(ATTENTION);
    const BYTES: usize = 2 * LANE;

    struct Tape {
        ptr: *const c_void,
        lane: usize,
        slot: Option<usize>,
        recorded: [bool; 2],
    }

    thread_local! {
        static LIVE: RefCell<Option<Tape>> = const { RefCell::new(None) };
    }

    pub(in crate::native_model) fn coexist_handle(
        slot: usize,
    ) -> io::Result<Option<*const c_void>> {
        LIVE.with_borrow_mut(|state| match state {
            None => Ok(None),
            Some(tape) => {
                if tape.slot.replace(slot).is_some() {
                    return Err(io::Error::other("Duplicate coexistence owner"));
                }
                Ok(Some(tape.ptr))
            }
        })
    }

    pub(in crate::native_model) struct Record {
        sizes: [usize; 3],
        output: Slice,
    }

    pub(in crate::native_model) fn coexist_record(
        start: usize,
        layer: usize,
    ) -> io::Result<Option<Record>> {
        if start != FULL {
            return Ok(None);
        }
        let (phase, sizes, relative) = match layer {
            5 => (0, RECURRENT, 0),
            7 => (1, ATTENTION, block(RECURRENT)),
            _ => return Ok(None),
        };
        LIVE.with_borrow_mut(|state| {
            let Some(tape) = state else {
                return Ok(None);
            };
            assert!(!tape.recorded[phase]);
            tape.recorded[phase] = true;
            let output = Slice {
                buffer: tape.slot.unwrap(),
                byte_offset: tape.lane * LANE + relative,
            };
            Ok(Some(Record { sizes, output }))
        })
    }

    pub(in crate::native_model) fn coexist_copy(
        encoder: &mut MetalEncoder<'_>,
        handles: &[*const c_void],
        record: Record,
        planes: [Slice; 3],
    ) -> io::Result<()> {
        let mut output = record.output;
        for (source, bytes) in planes.into_iter().zip(record.sizes) {
            assert_ne!(handles[source.buffer], handles[output.buffer]);
            assert_eq!(bytes % 16, 0);
            for s in [source, output] {
                assert!(s.byte_offset.checked_add(bytes).is_some());
                let ptr =
                    unsafe { lwie_metal_buffer_range(handles[s.buffer], s.byte_offset, bytes) };
                if ptr.is_null() {
                    return Err(io::Error::other("Coexistence plane outside its owner"));
                }
            }
            let words = u32::try_from(bytes / 16).unwrap();
            encoder.dispatch(
                Kernel::SpecCopy,
                words.div_ceil(256),
                256,
                &[source, output],
                Some((2, &words.to_le_bytes())),
            )?;
            output.byte_offset += bytes + GUARD;
        }
        encoder.buffer_barrier()
    }

    fn verify_guard(bytes: &[u8]) {
        for lane in bytes.chunks_exact(LANE) {
            let mut start = 0;
            for size in RECURRENT.into_iter().chain(ATTENTION) {
                let end = start + size;
                assert!(lane[end..end + GUARD].iter().all(|&b| b == 0xa6));
                start = end + GUARD;
            }
        }
    }

    #[test]
    #[ignore = "loads OmniCoder and requires exclusive GPU access"]
    fn device_queries_and_recurrent_w_owner_preserve_real_interleaved_layers() -> io::Result<()> {
        let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap())?;
        let len = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        let eos =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, len)?)?.eos();
        let mut model = NativeModel::load_sequences(reader, len, 51_200, 2)?;
        model.enable_speculation()?;
        model.set_prefill_attention(PrefillAttention::Block);
        model.set_fp16_prefill(true)?;
        assert!(model.prepare_plain_pair()?);
        assert!(model.pipelines.supports_prefill_device_q());
        assert!(model.pipelines.supports_recurrent_inputs());
        let installed = model.pipelines.recurrent_inputs_handle();
        let attempts = model.pipelines.device_q_setup_attempts;
        let handles = model.handles.clone();
        let prompts = [
            fixture("LWIE_TEST_RECURRENT_INPUT_A")?,
            fixture("LWIE_TEST_RECURRENT_INPUT_B")?,
        ];
        let mut tape = object(
            unsafe { lwie_metal_shared_buffer(model.device.0, BYTES) },
            "Coexistence tape",
        )?;
        let all = Slice {
            buffer: 0,
            byte_offset: 0,
        };
        // The tape copies planes while a block encodes, before a shared block runs.
        model.set_shared_prompt_blocks(1)?;
        let resident = model.metal_allocated_bytes();
        let mut baseline: Option<([Vec<u32>; 2], Image, Vec<u8>)> = None;

        for (owner, queries) in [(false, false), (true, true), (true, false), (false, true)] {
            reset_pair(&mut model)?;
            hybrid::RECURRENT_INPUTS.set((owner, 0));
            hybrid::DEVICE_Q_TEST.set((queries, 0));
            hybrid::DEVICE_Q_TRACE.with_borrow_mut(|trace| *trace = Some(Vec::new()));
            hybrid::RECURRENT_WEIGHT_FILLS.set([0, 0]);
            buffer_bytes(slice::from_mut(&mut tape), all, BYTES)?.fill(0xa6);
            let mut ids = [Vec::new(), Vec::new()];
            for lane in 0..2 {
                model.select(lane)?;
                LIVE.set(Some(Tape {
                    ptr: tape.0,
                    lane,
                    slot: None,
                    recorded: [false; 2],
                }));
                let first = model.greedy(&prompts[lane]);
                let record = LIVE.take().unwrap();
                ids[lane].push(first?);
                assert_eq!(record.recorded, [true; 2]);
                assert_eq!(record.slot, Some(model.handles.len() + 2));
            }
            for i in 1..CONTINUE {
                assert!(ids
                    .iter()
                    .all(|lane| !crate::qwen35::ends_generation(lane[i - 1], eos)));
                let next = model.step_sequences(&[(0, ids[0][i - 1]), (1, ids[1][i - 1])])?;
                for lane in 0..2 {
                    ids[lane].push(next[lane]);
                }
            }
            let trace = hybrid::DEVICE_Q_TRACE.with_borrow_mut(|trace| trace.take().unwrap());
            assert_eq!(trace.len(), if queries { 14 } else { 0 });
            assert!(trace.iter().all(|&(start, packed)| start as usize == FULL
                && packed.buffer == model.blocked_prefill.as_ref().unwrap().slot
                && packed.byte_offset == 160 * 1024 * 1024));
            assert_eq!(hybrid::RECURRENT_INPUTS.get().1, if owner { 96 } else { 0 });
            assert_eq!(
                hybrid::RECURRENT_WEIGHT_FILLS.get(),
                if owner { [92, 4] } else { [0, 0] }
            );
            assert_eq!(hybrid::DEVICE_Q_TEST.get().1, trace.len());
            assert_eq!(model.pipelines.recurrent_inputs_handle(), installed);
            assert_eq!(model.pipelines.device_q_setup_attempts, attempts);
            assert_eq!(model.handles, handles);
            assert_eq!(model.metal_allocated_bytes(), resident);
            let tape_bytes = buffer_bytes(slice::from_mut(&mut tape), all, BYTES)?;
            verify_guard(tape_bytes);
            let positions = [INPUTS + CONTINUE - 1; 2];
            if let Some((expected, state, native)) = &baseline {
                assert_eq!(&ids, expected);
                check_state(&model, positions, Some(state))?;
                assert!(
                    &*tape_bytes == native.as_slice(),
                    "real post-R4 and device-query layer bytes differ"
                );
            } else {
                baseline = Some((
                    ids,
                    check_state(&model, positions, None)?,
                    tape_bytes.to_vec(),
                ));
            }
            println!("P94_P79_EXACT owner={owner} queries={queries} recurrent={} attention={} bytes={BYTES} ranges=128",
                hybrid::RECURRENT_INPUTS.get().1, trace.len());
        }
        hybrid::RECURRENT_INPUTS.set((true, 0));
        hybrid::DEVICE_Q_TEST.set((true, 0));
        Ok(())
    }
}

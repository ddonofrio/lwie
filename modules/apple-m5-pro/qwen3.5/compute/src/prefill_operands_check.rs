//! The packed-weight prompt products (SPLASH-02) against the scalar
//! references and the staged FP16 route. The synthetic check needs Metal
//! TensorOps only. The ignored checks measure on the M5 Pro.
use super::*;
use crate::{
    int8_operands::{dot, quantize, GROUP},
    native_encoder::raw,
    q8::{Q8_BYTES, Q8_VALUES},
};

const NAMES: [(&str, u32); 10] = [
    ("lwie_prefill_half_weight", 128), ("lwie_prefill_half_tile64", 64),
    ("lwie_prefill_packed_tile", 64), ("lwie_prefill_packed_up", 64), ("lwie_prefill_int8_codes", 128),
    ("lwie_prefill_int8_rows", 64), ("lwie_prefill_int8_tiles", 64), ("lwie_prefill_int8_up", 64),
    ("lwie_prefill_ahead_first", 64), ("lwie_prefill_ahead_last", 64),
];
/// Positions in `NAMES`.
const WEIGHT: usize = 0;
const TILE64: usize = 1;
const PACKED: usize = 2;
const PACKED_UP: usize = 3;
const CODES: usize = 4;
const ROWS: usize = 5;
const TILES: usize = 6;
const INT8_UP: usize = 7;
const AHEAD_FIRST: usize = 8;
const AHEAD_LAST: usize = 9;

/// Past the test harness's capture, so that a passing log tells a run from a skip.
fn report(line: &str) {
    use std::io::Write;
    let _ = writeln!(io::stderr(), "PREFILL_OPERANDS {line}");
}

/// The Q8_0 scale decoder covers finite values. The test inputs hold a NaN.
fn half_to_f32(value: u16) -> f32 {
    if value >> 10 & 31 == 31 {
        return f32::from_bits(u32::from(value & 0x8000) << 16 | 0x7f80_0000 | u32::from(value & 1023) << 13);
    }
    crate::q8::half_to_f32(value)
}

struct Random(u32);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
}

struct Bench {
    device: OwnedMetal,
    queue: OwnedMetal,
    pipelines: Pipelines,
    states: Vec<OwnedMetal>,
}

impl Bench {
    /// `None` without a Metal device that offers the tensor operations.
    fn new() -> Option<Self> {
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        if device.0.is_null() { return None; }
        let queue = OwnedMetal(unsafe { lwie_metal_queue(device.0) });
        let names = NAMES.map(|(name, threads)| (name.to_string(), threads));
        let source = [include_str!("prefill_half.metal"), include_str!("prefill_packed.metal"),
            include_str!("prefill_int8.metal"), include_str!("prefill_ahead.metal")].join("\n");
        // A library that does not compile is an error in the source.
        let (_, states) = unsafe { raw::library(device.0, &source, &names) }.unwrap();
        let missing = NAMES.iter().zip(&states).filter(|(_, state)| state.is_none()).map(|((name, _), _)| *name).collect::<Vec<_>>();
        if !missing.is_empty() { report(&format!("no pipeline for {}", missing.join(", "))); }
        let states = states.into_iter().collect::<Option<Vec<_>>>()?;
        for int8 in [false, true] {
            if let Err(error) = unsafe { Pipelines::compile_packed_prefill(device.0, queue.0, int8) } {
                report(&format!("int8={int8} {error}"));
                return None;
            }
        }
        let pipelines = unsafe { Pipelines::compile(device.0) }.unwrap();
        Some(Self { device, queue, pipelines, states })
    }

    fn buffer(&self, bytes: usize) -> OwnedMetal {
        object(unsafe { lwie_metal_shared_buffer(self.device.0, bytes) }, "test buffer").unwrap()
    }

    /// Dispatch in order with a barrier after each and return the GPU seconds.
    fn run(&self, buffers: &[&OwnedMetal], work: &[(usize, u32, &[Slice], &[u32])]) -> f64 {
        self.run_with(buffers, work, true)
    }

    /// `ordered` false lets the dispatches overlap.
    fn run_with(&self, buffers: &[&OwnedMetal], work: &[(usize, u32, &[Slice], &[u32])], ordered: bool) -> f64 {
        let handles = buffers.iter().map(|b| b.0).collect::<Vec<_>>();
        let pending = Pending::begin(&self.queue).unwrap();
        let mut encoder = unsafe { MetalEncoder::new(pending.encoder.0, &self.pipelines, &handles) }.unwrap();
        for &(state, groups, slices, params) in work {
            let inline = params.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            encoder.dispatch_raw(&self.states[state], groups, NAMES[state].1, slices, &inline).unwrap();
            if ordered { crate::metal::Encoder::buffer_barrier(&mut encoder).unwrap(); }
        }
        pending.finish_timed().unwrap()
    }
}

fn contents(buffer: &OwnedMetal, bytes: usize) -> &mut [u8] {
    unsafe { slice::from_raw_parts_mut(lwie_metal_buffer_range(buffer.0, 0, bytes), bytes) }
}

fn floats(buffer: &OwnedMetal, count: usize) -> Vec<f32> {
    contents(buffer, count * 4).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

/// Q8_0 rows in file order.
fn weights(rows: usize, columns: usize, random: &mut Random) -> Vec<u8> {
    (0..rows * columns / Q8_VALUES).flat_map(|_| {
        // Scales from 2^-8 to 2^-5 with a full mantissa.
        let scale = (7 + random.next() % 3) << 10 | random.next() % 1024;
        let mut block = (scale as u16).to_le_bytes().to_vec();
        block.extend((0..Q8_VALUES).map(|_| (random.next() % 255) as u8 ^ 0x80));
        block.iter_mut().skip(2).for_each(|code| if *code == 0x80 { *code = 0x81 });
        block
    }).collect()
}

/// The resident layouts of `prefill::WeightLayout`.
fn arrange(packed: &[u8], rows: usize, columns: usize, layout: u32) -> Vec<u8> {
    let blocks = columns / Q8_VALUES;
    if layout == 0 { return packed.to_vec(); }
    let mut out = vec![0; packed.len()];
    for (i, block) in packed.chunks_exact(Q8_BYTES).enumerate() {
        let (row, b) = (i / blocks, i % blocks);
        let at = if layout == 2 { (row / 4 * blocks + b) * 4 + row % 4 } else { i };
        out[at * Q8_VALUES..(at + 1) * Q8_VALUES].copy_from_slice(&block[2..]);
        let scale = rows * columns + at * 2;
        out[scale..scale + 2].copy_from_slice(&block[..2]);
    }
    out
}

fn inputs(count: usize, random: &mut Random) -> Vec<u16> {
    // Magnitudes from 2^-6 to 2 with a full mantissa and either sign.
    (0..count).map(|_| ((random.next() % 2) << 15 | (9 + random.next() % 7) << 10 | random.next() % 1024) as u16).collect()
}

fn at(buffer: usize, byte_offset: usize) -> Slice { Slice { buffer, byte_offset } }

#[test]
fn packed_products_match_the_scalar_references_in_every_layout() {
    let Some(bench) = Bench::new() else {
        report("skipped: no Metal device with the required tensor operations");
        return;
    };
    const M: usize = 128;
    const K: usize = 512;
    const N: usize = 128;
    let mut random = Random(28);
    let packed = weights(M, K, &mut random);
    let mut x = inputs(N * K, &mut random);
    x[..GROUP].fill(0);
    x[K + 5] = 0x7e00; // One NaN input reaches every output of position 1.
    let gate = (0..N * M).map(|i| (i % 23) as f32 * 0.25 - 2.5).collect::<Vec<_>>();
    let real = x.iter().map(|&h| half_to_f32(h)).collect::<Vec<_>>();
    let coded = real.chunks_exact(K).map(|row| quantize(row).unwrap()).collect::<Vec<_>>();
    let rows = packed.chunks_exact(K / Q8_VALUES * Q8_BYTES).collect::<Vec<_>>();
    // Exact product and the sum of its magnitudes, which bounds the FP32 fold.
    let exact = |position: usize, row: usize| {
        let input = &real[position * K..(position + 1) * K];
        rows[row].chunks_exact(Q8_BYTES).zip(input.chunks_exact(Q8_VALUES)).fold((0f64, 0f64), |sum, (block, x)| {
            let d = f64::from(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
            block[2..].iter().zip(x).fold(sum, |(s, a), (&w, &x)| {
                let term = d * f64::from(w as i8) * f64::from(x);
                (s + term, a + term.abs())
            })
        })
    };
    let activate = |gate: f32, up: f32| gate / (1.0 + (-gate).exp()) * up;

    let (xb, codes, y, up, gb) = (bench.buffer(N * K * 2), bench.buffer(N * K / 16 * 17), bench.buffer(N * M * 4),
        bench.buffer(N * M * 2), bench.buffer(N * M * 4));
    contents(&xb, N * K * 2).copy_from_slice(&x.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>());
    contents(&gb, N * M * 4).copy_from_slice(&gate.iter().flat_map(|g| g.to_le_bytes()).collect::<Vec<_>>());
    for layout in 0..3u32 {
        let wb = bench.buffer(packed.len());
        contents(&wb, packed.len()).copy_from_slice(&arrange(&packed, M, K, layout));
        let buffers = [&wb, &xb, &codes, &y, &up, &gb];
        let (w, x, c, s, y_at, up_at, g) =
            (at(0, 0), at(1, 0), at(2, 0), at(2, N * K), at(3, 0), at(4, 0), at(5, 0));
        let params = [M as u32, (K / 32) as u32, layout, M as u32, (N / 32) as u32];
        let groups = (M / 64 * (N / 64)) as u32;
        let halves = |buffer: &OwnedMetal| contents(buffer, N * M * 2).chunks_exact(2)
            .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect::<Vec<_>>();

        bench.run(&buffers, &[(PACKED, groups, &[w, x, y_at], &params), (PACKED_UP, groups, &[w, x, g, up_at], &params)]);
        for (i, (&got, &fused)) in floats(&y, N * M).iter().zip(&halves(&up)).enumerate() {
            let (position, row) = (i / M, i % M);
            if position == 1 { assert!(got.is_nan() && fused.is_nan()); continue; }
            let (want, size) = exact(position, row);
            // Each weight is rounded to FP16 first.
            assert!((f64::from(got) - want).abs() <= size * 6e-4, "packed layout={layout} {position},{row}: {got} {want}");
            let expected = activate(gate[i], got);
            assert!((fused - expected).abs() <= expected.abs() * 1e-3 + 1e-6, "packed up {fused} {expected}");
        }

        let product = if layout == 2 { TILES } else { ROWS };
        bench.run(&buffers, &[(CODES, (N * K / 8192) as u32, &[x, c, s], &[]), (product, groups, &[w, c, s, y_at], &params)]);
        let stored = contents(&codes, N * K / 16 * 17).to_vec();
        let output = floats(&y, N * M);
        for (position, reference) in coded.iter().enumerate() {
            for (g, &scale) in reference.scales.iter().enumerate() {
                let index = N * K + (position * K / GROUP + g) * 4;
                let got = f32::from_le_bytes(stored[index..index + 4].try_into().unwrap());
                assert!(got.is_nan() == scale.is_nan() && (scale.is_nan() || (got - scale).abs() <= scale * 3e-7),
                    "scale {position},{g}: {got} {scale}");
            }
            // The device division may differ in the last bit, which moves a
            // value that is halfway between two codes.
            let moved = reference.codes.iter().zip(&stored[position * K..(position + 1) * K])
                .map(|(&a, &b)| (i32::from(a) - i32::from(b as i8)).abs()).collect::<Vec<_>>();
            assert!(moved.iter().all(|&d| d <= 1) && moved.iter().sum::<i32>() <= 2, "codes of position {position}");
            // The fold must match the device's own codes and scales.
            let mut own = reference.clone();
            own.codes = stored[position * K..(position + 1) * K].iter().map(|&b| b as i8).collect();
            for row in 0..M {
                let (got, want) = (output[position * M + row], dot(rows[row], &own).unwrap());
                if position == 1 { assert!(got.is_nan() && want.is_nan()); continue; }
                let bound = exact(position, row).1 * 4e-6;
                assert!((f64::from(got) - f64::from(want)).abs() <= bound, "int8 layout={layout} {position},{row}: {got} {want}");
            }
        }
        if layout != 2 {
            bench.run(&buffers, &[(INT8_UP, groups, &[w, c, s, g, up_at], &params)]);
            for (i, &fused) in halves(&up).iter().enumerate() {
                if i / M == 1 { assert!(fused.is_nan()); continue; }
                let expected = activate(gate[i], output[i]);
                assert!((fused - expected).abs() <= expected.abs() * 1e-3 + 1e-6, "int8 up {fused} {expected}");
            }
        }
    }
    report("scalar references matched in 3 layouts");
}

/// The product-rate measurement of SPLASH-02: GPU time of each route at the
/// feed-forward shapes over synthetic operands, for blocks of several widths.
/// It needs no model.
#[test]
#[ignore = "measures the Apple M5 Pro and requires an idle GPU"]
fn packed_products_report_rates_at_feed_forward_shapes() {
    const WIDEST: usize = 2048;
    const ROUNDS: usize = 8;
    let bench = Bench::new().expect("Metal tensor operations");
    let mut random = Random(2028);
    let packed = weights(4096, 12288, &mut random);
    let x = inputs(WIDEST * 12288, &mut random);
    let bytes = x.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>();
    for (n, (m, k, layout)) in [64, 256, 1024, WIDEST].into_iter()
        .flat_map(|n| [(12288usize, 4096usize, 1u32), (4096, 12288, 2)].map(|shape| (n, shape)))
    {
        let wb = bench.buffer(packed.len());
        contents(&wb, packed.len()).copy_from_slice(&arrange(&packed, m, k, layout));
        let (staged, xb, y) = (bench.buffer(m * k * 2), bench.buffer(n * k * 2), bench.buffer(n * m * 4));
        contents(&xb, n * k * 2).copy_from_slice(&bytes[..n * k * 2]);
        let next = bench.buffer(m * k * 2);
        let buffers = [&wb, &staged, &xb, &y, &next];
        let (w, h, x, out) = (at(0, 0), at(1, 0), at(2, 0), at(3, 0));
        let scales = at(1, n * k);
        let shape = [m as u32, (k / 32) as u32, layout, 0];
        let dense = [m as u32, (k / 32) as u32, k as u32, m as u32, (n / 32) as u32];
        let params = [m as u32, (k / 32) as u32, layout, m as u32, (n / 32) as u32];
        let groups = (m / 64 * (n / 64)) as u32;
        let product = if layout == 2 { TILES } else { ROWS };
        let expand = [(WEIGHT, (m * k / 512) as u32, &[w, h][..], &shape[..])];
        let multiply = [(TILE64, groups, &[h, x, out][..], &dense[..])];
        // The product of this tensor while the next one expands elsewhere.
        let overlap = [multiply[0], (WEIGHT, (m * k / 512) as u32, &[w, at(4, 0)][..], &shape[..])];
        let tile = [(PACKED, groups, &[w, x, out][..], &params[..])];
        let code = [(CODES, (n * k / 8192) as u32, &[x, h, scales][..], &[][..])];
        let int8 = [(product, groups, &[w, h, scales, out][..], &params[..])];

        // The product expands a share of the next tensor in each threadgroup.
        let shared = [&dense[..], &[m as u32, (k / 32) as u32, layout, groups]].concat();
        let shared_slices = [h, x, out, w, at(4, 0)];
        let ahead = [AHEAD_FIRST, AHEAD_LAST].map(|kernel| [(kernel, groups, &shared_slices[..], &shared[..])]);

        bench.run(&buffers, &expand);
        bench.run(&buffers, &multiply);
        let reference = contents(&y, n * m * 4).to_vec();
        bench.run(&buffers, &tile);
        let same = reference == contents(&y, n * m * 4);
        for work in &ahead {
            contents(&next, m * k * 2).fill(0);
            contents(&y, n * m * 4).fill(0);
            bench.run(&buffers, work);
            assert!(reference == contents(&y, n * m * 4), "product differs with an expansion inside");
            assert!(contents(&staged, m * k * 2) == contents(&next, m * k * 2), "expansion differs inside a product");
        }

        let mut times: [Vec<f64>; 8] = Default::default();
        for round in 0..ROUNDS + 1 {
            // The first round warms up. The order is mirrored in the others.
            let mut sample = [0.0; 8];
            let mut arms = [0, 1, 2, 3, 4, 5];
            if round % 2 == 1 { arms.reverse(); }
            for arm in arms {
                match arm {
                    0 => { sample[0] = bench.run(&buffers, &expand); sample[1] = bench.run(&buffers, &multiply); }
                    1 => sample[2] = bench.run(&buffers, &tile),
                    2 => sample[5] = bench.run_with(&buffers, &overlap, false),
                    // `staged` holds int8 codes after the last arm.
                    3 | 4 => { bench.run(&buffers, &expand); sample[3 + arm] = bench.run(&buffers, &ahead[arm - 3]); }
                    _ => { sample[3] = bench.run(&buffers, &code); sample[4] = bench.run(&buffers, &int8); }
                }
            }
            if round > 0 { times.iter_mut().zip(sample).for_each(|(all, s)| all.push(s * 1e3)); }
        }
        println!("PREFILL_RATE shape={m}x{k}x{n} packed_bit_equal={same}");
        for (name, all) in ["expand_weights", "fp16_product", "packed_product", "code_inputs", "int8_product", "fp16_product_and_next_weights",
            "next_weights_first_in_product", "next_weights_last_in_product"].iter().zip(&mut times) {
            all.sort_by(f64::total_cmp);
            let median = (all[ROUNDS / 2 - 1] + all[ROUNDS / 2]) / 2.0;
            println!("PREFILL_RATE shape={m}x{k}x{n} stage={name} median_ms={median:.3} min_ms={:.3} max_ms={:.3} tflops={:.2}",
                all[0], all[ROUNDS - 1], 2e-9 * (m * k * n) as f64 / median);
        }
    }
}

#[cfg(feature = "sampling")]
fn live_state(model: &mut NativeModel, kept: usize) -> Vec<Vec<u8>> {
    use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};
    let mut ranges = Vec::new();
    for stored in model.bindings.workspace.persistent() {
        match stored {
            Persistent::Recurrent { history, state } => ranges.extend([(history.start, history.byte_len), (state.start, state.byte_len)]),
            Persistent::Attention { key, value } => ranges.extend([(key.start, kept * KV_SLOT_BYTES), (value.start, kept * KV_SLOT_BYTES)]),
        }
    }
    ranges.push((model.bindings.workspace.output().logits, VOCABULARY as usize * 4));
    ranges.into_iter().map(|(start, len)| buffer_bytes(&mut model.buffers, start, len).unwrap().to_vec()).collect()
}

/// Outputs, memory and prompt time of the choices on one loaded model. Staged
/// runs as two arms, whose difference is the noise of the instrument.
/// LWIE_TEST_ARMS names the others: shared and a number of blocks per
/// expansion (default shared4), wide (blocks of 4,096), packed and int8.
/// LWIE_TEST_LONG_IDS adds prompts from comma-separated files of IDs, and
/// LWIE_TEST_PREFIXES adds the first tokens of the code prompt at each length.
/// LWIE_TEST_FIXTURES=0 leaves out the 3K code and prose prompts.
/// LWIE_TEST_OUTPUTS sets the compared output tokens (0 only times) and
/// LWIE_TEST_ROUNDS the timed rounds (0 only compares). Time in a process of its
/// own: a prompt that follows a long generation gives a biased time. Every timed
/// prompt also follows the same untimed one.
#[test]
#[cfg(feature = "sampling")]
#[ignore = "loads the 9B model and requires exclusive GPU access"]
fn prefill_operands_report_outputs_and_prompt_time() {
    use std::{env, fs::{self, File}, io::BufReader, time::Instant};
    use crate::sample::Params;
    let mut arms = vec![("staged", PrefillOperands::Staged), ("staged_again", PrefillOperands::Staged)];
    let names = env::var("LWIE_TEST_ARMS").unwrap_or("shared4".to_string());
    for name in names.split(',') {
        arms.push(match name {
            "wide" => (name, PrefillOperands::Staged),
            "packed" => (name, PrefillOperands::Packed),
            "int8" => (name, PrefillOperands::Int8),
            _ => (name, PrefillOperands::Shared(name.strip_prefix("shared").and_then(|n| n.parse().ok())
                .unwrap_or_else(|| panic!("unknown arm {name}")))),
        });
    }
    let width = |arm: &str| if arm == "wide" { 4096 } else { 0 };
    let count = |name: &str, default: usize| env::var(name).map_or(default, |v| v.parse().unwrap());
    let (outputs, rounds) = (count("LWIE_TEST_OUTPUTS", 1024), count("LWIE_TEST_ROUNDS", 0));
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer = crate::bpe::ByteBpe::from_gguf(gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
    let code = crate::text::encode(&tokenizer, include_str!("../tests/fixtures/python_decode_3000.py")).unwrap();
    let prose = crate::text::encode(&tokenizer, include_str!("../tests/fixtures/quijote_3000.txt")).unwrap();
    let mut prompts = env::var("LWIE_TEST_PREFIXES").iter().flat_map(|list| list.split(',')).filter(|n| !n.is_empty())
        .map(|n| ("code_prefix".to_string(), code[..n.trim().parse().unwrap()].to_vec())).collect::<Vec<_>>();
    let before = code.clone();
    if count("LWIE_TEST_FIXTURES", 1) != 0 {
        prompts.extend([("code".to_string(), code), ("prose".to_string(), prose)]);
    }
    for path in env::var("LWIE_TEST_LONG_IDS").iter().flat_map(|list| list.split(',')).filter(|p| !p.is_empty()) {
        let text = fs::read_to_string(path).unwrap();
        let ids = text.trim().trim_start_matches('[').trim_end_matches(']').split(',')
            .map(|id| id.trim().parse().unwrap()).collect();
        prompts.push((path.to_string(), ids));
    }
    let longest = prompts.iter().map(|(_, ids)| ids.len()).max().unwrap().max(before.len());
    let mut model = NativeModel::load(reader, size, longest + outputs + 1).unwrap();
    model.set_fp16_prefill(true).unwrap();
    for (name, prompt) in &prompts {
        let n = prompt.len();
        for (policy, params) in [("greedy", None), ("sampled", Some(Params::recommended(20261223)))] {
            if outputs == 0 { break; }
            let mut reference: Option<(Vec<u32>, Vec<Vec<u8>>)> = None;
            for &(arm, choice) in &arms {
                model.set_prefill_operands(choice).unwrap();
                model.set_prefill_width(width(arm)).unwrap();
                model.reset().unwrap();
                model.set_sampling(params).unwrap();
                let mut ids = vec![model.greedy(prompt).unwrap()];
                let state = live_state(&mut model, n);
                while ids.len() < outputs { ids.push(model.greedy(&[*ids.last().unwrap()]).unwrap()); }
                let metal = model.metal_allocated_bytes();
                let extra = super::hybrid::SHARED_BYTES.take();
                let (want, exact) = reference.get_or_insert_with(|| (ids.clone(), state.clone()));
                let differs = ids.iter().zip(want.iter()).position(|(a, b)| a != b);
                println!("PREFILL_OUTPUT prompt={name} n={n} policy={policy} arm={arm} first_different_output={differs:?} \
                    of={outputs} state_bit_equal={} metal_bytes={metal} shared_bytes={extra}", &state == exact);
            }
        }
        model.set_sampling(None).unwrap();
        if rounds == 0 { continue; }
        let mut times = vec![Vec::new(); arms.len()];
        for round in 0..=rounds {
            // The first round warms up. The order is mirrored in the others.
            let mut order = (0..arms.len()).collect::<Vec<_>>();
            if round % 2 == 1 { order.reverse(); }
            for arm in order {
                // The same run precedes every sample, whatever its arm.
                model.set_prefill_operands(PrefillOperands::Staged).unwrap();
                model.set_prefill_width(width(arms[arm].0)).unwrap();
                model.reset().unwrap();
                model.greedy(&before).unwrap();
                model.set_prefill_operands(arms[arm].1).unwrap();
                model.reset().unwrap();
                let start = Instant::now();
                model.greedy(prompt).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if round > 0 { times[arm].push(ms); }
            }
        }
        for ((arm, _), all) in arms.iter().zip(&times) {
            println!("PREFILL_TIME prompt={name} n={n} arm={arm} samples_ms={all:.2?}");
            let saved = all.iter().zip(&times[0]).map(|(candidate, control)| control - candidate).collect();
            let (time, saving) = (spread(all.clone()), spread(saved));
            println!("PREFILL_TIME prompt={name} n={n} arm={arm} median_ms={:.2} min={:.2} max={:.2} tokens_s={:.1} \
                saving_ms={:.2} saving_min={:.2} saving_max={:.2}", time[1], time[0], time[2],
                n as f64 * 1e3 / time[1], saving[1], saving[0], saving[2]);
        }
    }
    model.set_prefill_operands(PrefillOperands::Staged).unwrap();
}

/// Minimum, median and maximum.
#[cfg(feature = "sampling")]
fn spread(mut all: Vec<f64>) -> [f64; 3] {
    all.sort_by(f64::total_cmp);
    [all[0], (all[(all.len() - 1) / 2] + all[all.len() / 2]) / 2.0, all[all.len() - 1]]
}

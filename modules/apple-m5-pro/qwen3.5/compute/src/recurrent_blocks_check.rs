//! Device check of the recurrence in blocks of positions, on what a real prompt
//! gives it: both kernels of each recurrent layer against the formulas in f64.
use super::{prompt_space_check::load, *};
use crate::{
    metal::{Encoder, Kernel},
    model_bindings::BoundMixer,
    prefill::Recurrence,
    qwen35::{RECURRENT_QKV, WIDTH},
};
use std::cell::RefCell;

const ROWS: usize = 2048;
const RAW: usize = RECURRENT_QKV as usize;
const HIDDEN: usize = WIDTH as usize;
const HEAD: usize = 128;
const HEADS: usize = HIDDEN / HEAD;
const GATE_STRIDE: usize = 64;
/// Bytes of the raw projections, Z, the two gates, the ring and the state.
const INPUTS: [usize; 6] = [ROWS * RAW * 4, ROWS * HIDDEN * 4, ROWS * GATE_STRIDE * 4, ROWS * GATE_STRIDE * 4,
    3 * RAW * 4, HIDDEN * HEAD * 4];
const SLOT: usize = INPUTS[0] + INPUTS[1] + 2 * INPUTS[2] + INPUTS[4] + INPUTS[5];
/// Both kernels write what the output projection reads, in FP16.
const OUTPUT: usize = ROWS * HIDDEN * 2;

/// Blocks to keep, and the buffer that takes them in this order.
struct Capture {
    buffer: *const c_void,
    at: Option<usize>,
    wanted: Vec<(usize, usize)>,
    taken: usize,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

/// The buffer that a prompt adds at place `at` of its table, while a check captures.
pub(super) fn handle(at: usize) -> Option<*const c_void> {
    CAPTURE.with_borrow_mut(|capture| capture.as_mut().map(|c| { c.at = Some(at); c.buffer }))
}

/// Copy `inputs`, which the recurrence of `layer` is about to read, if a check wants them.
pub(super) fn capture(e: &mut MetalEncoder<'_>, start: usize, layer: usize, inputs: [Slice; 6]) -> io::Result<()> {
    let to = CAPTURE.with_borrow_mut(|capture| {
        let c = capture.as_mut()?;
        let index = c.wanted.iter().position(|&w| w == (start, layer))?;
        c.taken += 1;
        Some(Slice { buffer: c.at?, byte_offset: index * SLOT })
    });
    let Some(mut to) = to else { return Ok(()) };
    e.buffer_barrier()?;
    for (from, bytes) in inputs.into_iter().zip(INPUTS) {
        let words = (bytes / 16) as u32;
        e.dispatch(Kernel::SpecCopy, words.div_ceil(256), 256, &[from, to], Some((2, &words.to_le_bytes())))?;
        to.byte_offset += bytes;
    }
    e.buffer_barrier()
}

fn floats(buffer: &OwnedMetal, at: usize, bytes: usize) -> &[f32] {
    let raw = unsafe { lwie_metal_buffer_range(buffer.0, at, bytes) };
    assert!(!raw.is_null() && raw as usize % 4 == 0);
    unsafe { slice::from_raw_parts(raw.cast(), bytes / 4) }
}

/// The state and the output of one value head after a block, in f64, from the
/// inputs in the order of `INPUTS` and the weights `[convolution, a, bias, norm]`.
fn reference(head: usize, start: usize, [raw, z, alpha, beta, ring, state]: [&[f32]; 6],
    [convolution, a, bias, norm]: [&[f32]; 4]) -> (Vec<f64>, Vec<f64>)
{
    let tapped = |row: usize, channel: usize| {
        let sum: f64 = (0..4).map(|tap| {
            let x = if row + tap >= 3 { raw[(row + tap - 3) * RAW + channel] } else { ring[(start + row + tap) % 3 * RAW + channel] };
            f64::from(x) * f64::from(convolution[channel * 4 + tap])
        }).sum();
        sum / (1.0 + (-sum).exp())
    };
    let unit = |row, first| {
        let mut x: [f64; HEAD] = std::array::from_fn(|i| tapped(row, first + i));
        let scale = (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
        x.iter_mut().for_each(|v| *v /= scale);
        x
    };
    let mut s: Vec<f64> = state[head * HEAD * HEAD..][..HEAD * HEAD].iter().map(|&v| f64::from(v)).collect();
    let mut output = Vec::with_capacity(ROWS * HEAD);
    let own = head % 16 * HEAD;
    for row in 0..ROWS {
        let (q, k) = (unit(row, own), unit(row, HIDDEN / 2 + own));
        let gate = |logits: &[f32]| f64::from(logits[row * GATE_STRIDE + head]);
        let decay = ((gate(alpha) + f64::from(bias[head])).exp().ln_1p() * f64::from(a[head])).exp();
        let b = 1.0 / (1.0 + (-gate(beta)).exp());
        let line: Vec<f64> = s.chunks_exact_mut(HEAD).enumerate().map(|(r, s)| {
            let read: f64 = s.iter_mut().zip(&k).map(|(s, k)| { *s *= decay; *s * k }).sum();
            let update = (tapped(row, HIDDEN + head * HEAD + r) - read) * b;
            s.iter_mut().zip(&k).zip(&q).map(|((s, k), q)| { *s += update * k; *s * q }).sum::<f64>() / (HEAD as f64).sqrt()
        }).collect();
        let scale = 1.0 / (line.iter().map(|v| v * v).sum::<f64>() / HEAD as f64 + 1e-6).sqrt();
        output.extend(line.iter().enumerate().map(|(r, v)| {
            let gate = f64::from(z[row * HIDDEN + head * HEAD + r]);
            v * scale * f64::from(norm[r]) * gate / (1.0 + (-gate).exp())
        }));
    }
    (s, output)
}

/// The largest error of each of two arms, and the largest value of the reference.
#[derive(Clone, Copy, Default)]
struct Errors { arms: [f64; 2], largest: f64 }

impl Errors {
    fn add(&mut self, exact: f64, arms: [f64; 2]) {
        for (worst, value) in self.arms.iter_mut().zip(arms) {
            assert!(value.is_finite());
            *worst = worst.max((exact - value).abs());
        }
        self.largest = self.largest.max(exact.abs());
    }

    fn join(&mut self, other: Self) {
        for (a, b) in self.arms.iter_mut().zip(other.arms) { *a = a.max(b); }
        self.largest = self.largest.max(other.largest);
    }

    fn passes(&self) -> bool { self.arms[1] <= (2.0 * self.arms[0]).max(1e-5 * self.largest) }
}

/// The first and the fourth block of a prompt of 10,000 tokens, every recurrent layer.
/// Both kernels take the same inputs. The largest error of the blocks of positions,
/// in the outgoing state and in the output, may be twice that of the steps, or 1e-5
/// of the largest value of that plane.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn the_recurrence_in_blocks_follows_the_formulas_as_the_steps_do() {
    let (mut model, ids) = load(65_536);
    model.set_prompt_forms("tail_kernels,staged_inputs,recurrent_blocks".parse().unwrap());
    assert!(model.pipelines.supports_recurrent_blocks() && model.pipelines.supports_staged_inputs()
        && model.pipelines.supports_half_delta_four());
    model.set_prompt_forms(Default::default());
    // The blocks run one after the other, so that each copy is in the order of the pass.
    model.set_shared_prompt_blocks(1).unwrap();
    let layers: Vec<usize> = model.bindings.layers().iter().enumerate()
        .filter(|(_, l)| matches!(l.mixer, BoundMixer::Recurrent { .. })).map(|(i, _)| i).collect();
    assert_eq!(layers.len(), 24);
    let buffer = |bytes| object(unsafe { lwie_metal_shared_buffer(model.device.0, bytes) }, "Cannot allocate the check's buffer").unwrap();
    // What each arm changes or writes. The raw rows are in the first arm's place only.
    let places = [INPUTS[0], INPUTS[4], INPUTS[5], ROWS * HEADS * 8, ROWS * HIDDEN * 4, OUTPUT,
        INPUTS[4], INPUTS[5], ROWS * HIDDEN * 4, ROWS / 16 * HEADS * 2304, OUTPUT];
    let (kept, work) = (buffer(4 * 2 * SLOT), buffer(places.iter().sum()));
    let mut failures = Vec::new();
    for layers in layers.chunks(4) {
        let wanted: Vec<_> = layers.iter().flat_map(|&layer| [(0, layer), (3 * ROWS, layer)]).collect();
        CAPTURE.set(Some(Capture { buffer: kept.0, at: None, wanted: wanted.clone(), taken: 0 }));
        model.reset().unwrap();
        model.greedy(&ids[..10_000]).unwrap();
        assert_eq!(CAPTURE.take().unwrap().taken, wanted.len());
        for (index, (start, layer)) in wanted.into_iter().enumerate() {
            let BoundMixer::Recurrent { weights, .. } = &model.bindings.layers()[layer].mixer else { unreachable!() };
            let weights = [weights.qkv, weights.convolution, weights.a, weights.dt_bias, weights.norm];
            let [_, convolution, a, dt_bias, norm] = weights;
            let mut handles = model.handles.clone();
            let base = handles.len();
            handles.extend([kept.0, work.0]);
            let mut at = index * SLOT;
            let inputs = INPUTS.map(|bytes| { let own = Slice { buffer: base, byte_offset: at }; at += bytes; own });
            let mut at = 0;
            let [raw, ring, state, gates, mixed, x, block_ring, block_state, pairs, solved, block_x] =
                places.map(|bytes| { let own = Slice { buffer: base + 1, byte_offset: at }; at += bytes; own });
            let [from_raw, z, alpha, beta, from_ring, from_state] = inputs;
            let command = Pending::begin(&model.queue).unwrap();
            let mut e = unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles).unwrap() };
            for (from, to, bytes) in [(from_raw, raw, INPUTS[0]), (from_ring, ring, INPUTS[4]), (from_ring, block_ring, INPUTS[4]),
                (from_state, state, INPUTS[5]), (from_state, block_state, INPUTS[5])]
            {
                let words = (bytes / 16) as u32;
                e.dispatch(Kernel::SpecCopy, words.div_ceil(256), 256, &[from, to], Some((2, &words.to_le_bytes()))).unwrap();
            }
            e.buffer_barrier().unwrap();
            let rows = ROWS as u32;
            let chunk = [rows, (start % 3) as u32].map(u32::to_le_bytes);
            let epsilon = 1e-6f32.to_le_bytes();
            let mut run = |kernel, groups, threads, bindings: &[Slice], inline: &[u8]| {
                e.dispatch(kernel, groups, threads, bindings, Some((bindings.len(), inline))).unwrap();
                e.buffer_barrier().unwrap();
            };
            // The usual pass.
            run(Kernel::PrefillConv, 64, 128, &[raw, ring, convolution], chunk.as_flattened());
            run(Kernel::PrefillDeltaInputs, rows * 32, 32, &[raw, alpha, beta, dt_bias, a, gates], &epsilon);
            run(Kernel::PrefillHalfDeltaFour, 256, 128, &[raw, gates, state, mixed], &rows.to_le_bytes());
            run(Kernel::PrefillStagedOutput, rows * 32, 32, &[mixed, z, norm, x], &epsilon);
            // The blocks of positions, as `solve_recurrence` runs them.
            let r = Recurrence { qkv: from_raw, z, alpha, beta, history: block_ring, state: block_state, convolution, a, dt_bias, norm,
                pairs, solved, mixed: block_x };
            for (kernel, groups, threads, bindings) in r.dispatches(rows, block_x) {
                run(kernel, groups, threads, &bindings, chunk.as_flattened());
            }
            command.finish().unwrap();

            let planes: [&[f32]; 6] = std::array::from_fn(|i| floats(&kept, inputs[i].byte_offset, INPUTS[i]));
            let own = [(convolution, RAW * 16), (a, HEADS * 4), (dt_bias, HEADS * 4), (norm, HEAD * 4)].map(|(slice, bytes)|
                floats(&model.buffers[slice.buffer], slice.byte_offset, bytes));
            let of_work = |slice: Slice, bytes| floats(&work, slice.byte_offset, bytes);
            assert!(of_work(ring, INPUTS[4]).iter().zip(of_work(block_ring, INPUTS[4])).all(|(a, b)| a.to_bits() == b.to_bits()), "ring");
            let states = [state, block_state].map(|slice| of_work(slice, INPUTS[5]));
            let outputs = [x, block_x].map(|slice| {
                let words = of_work(slice, OUTPUT);
                unsafe { slice::from_raw_parts(words.as_ptr().cast::<u16>(), ROWS * HIDDEN) }
            });
            let [mut of_state, mut of_output] = [Errors::default(); 2];
            std::thread::scope(|scope| {
                let heads: Vec<_> = (0..HEADS).map(|head| scope.spawn(move || {
                    let (state, output) = reference(head, start, planes, own);
                    let [mut of_state, mut of_output] = [Errors::default(); 2];
                    for (i, &exact) in state.iter().enumerate() {
                        of_state.add(exact, states.map(|s| f64::from(s[head * HEAD * HEAD + i])));
                    }
                    for (i, &exact) in output.iter().enumerate() {
                        of_output.add(exact, outputs.map(|o| f64::from(crate::q8::half_to_f32(o[i / HEAD * HIDDEN + head * HEAD + i % HEAD]))));
                    }
                    (of_state, of_output)
                })).collect();
                for head in heads {
                    let (state, output) = head.join().unwrap();
                    of_state.join(state);
                    of_output.join(output);
                }
            });
            for (plane, errors) in [("state", of_state), ("output", of_output)] {
                let Errors { arms: [steps, blocks], largest } = errors;
                let pass = errors.passes();
                println!("RECURRENT_KERNEL layer={layer} start={start} plane={plane} steps={steps:.3e} blocks={blocks:.3e} \
                    largest={largest:.3e} pass={pass}");
                if !pass { failures.push(format!("{layer} {start} {plane}")); }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

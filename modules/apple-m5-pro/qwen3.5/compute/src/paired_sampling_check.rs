use std::{env, fs::File, io::BufReader};

use super::*;
use crate::native_model::{buffer_bytes, Pending};
use crate::{
    attention_inputs::KV_SLOT_BYTES,
    decode_workspace::Persistent,
    metal::{SpecLayout, SpecWidth},
    native_encoder::MetalEncoder,
    sample::Candidate,
    spec_q8::Projection,
    vocab_prune::{encode_top_full, read_top, TOP_BYTES},
};

fn state(model: &mut NativeModel) -> Vec<Vec<u8>> {
    let mut result = Vec::new();
    for lane in 0..2 {
        let used = model.position_of(lane).unwrap() * KV_SLOT_BYTES;
        for layer in model
            .bindings
            .workspace
            .persistent_of(lane)
            .unwrap()
            .to_vec()
        {
            match layer {
                Persistent::Attention { key, value } => {
                    for range in [key, value] {
                        result.push(
                            buffer_bytes(&mut model.buffers, range.start, used)
                                .unwrap()
                                .to_vec(),
                        );
                    }
                }
                Persistent::Recurrent { history, state } => {
                    for range in [history, state] {
                        result.push(
                            buffer_bytes(&mut model.buffers, range.start, range.byte_len)
                                .unwrap()
                                .to_vec(),
                        );
                    }
                }
            }
        }
    }
    result
}

fn full(e: &mut MetalEncoder, model: &Bindings, scratch: &Scratch, count: usize) -> io::Result<()> {
    let projection = Projection {
        layout: SpecLayout::Vocab,
        width: SpecWidth::Two,
        rows: ROWS as u32,
        columns: WIDTH as u32,
        x_stride: WIDTH as u32,
        y_stride: ROWS as u32,
    };
    projection.encode(
        e,
        &[model.output, at(model.output, HIGH_BYTES)],
        scratch.final_row(0),
        scratch.logits(0),
    )?;
    e.buffer_barrier()?;
    for lane in 0..2 {
        let area = scratch.top_area(lane);
        let tiles = Slice {
            byte_offset: area.byte_offset - TILE_CANDIDATE_BYTES,
            ..area
        };
        encode_top_full(e, scratch.logits(lane), tiles, area, count)?;
    }
    Ok(())
}

fn scores(model: &NativeModel, filtered: bool) -> ([Vec<Candidate>; 2], Vec<u8>) {
    let spec = &model.speculation.as_ref().unwrap().scratch;
    let cmd = Pending::begin(&model.queue).unwrap();
    {
        let mut e =
            unsafe { MetalEncoder::new(cmd.encoder.0, &model.pipelines, &model.handles) }.unwrap();
        if filtered {
            encode(
                &mut e,
                &model.bindings,
                spec,
                model.paired_sampling.as_ref().unwrap().binding,
            )
            .unwrap();
        } else {
            full(&mut e, &model.bindings, spec, SEEDS as usize).unwrap();
        }
    }
    cmd.finish().unwrap();
    let logits = model
        .speculation_bytes(spec.logits(0), 2 * ROWS * 4)
        .unwrap();
    let top = std::array::from_fn(|i| {
        let area = model
            .speculation_bytes(spec.top_area(i), TOP_BYTES)
            .unwrap();
        read_top(area, SEEDS as usize)
            .map(|p| p.0)
            .unwrap_or_else(|| {
                let from = i * ROWS * 4;
                let scores = logits[from..from + ROWS * 4]
                    .chunks_exact(4)
                    .enumerate()
                    .map(|(id, v)| (id as u32, f32::from_le_bytes(v.try_into().unwrap())))
                    .collect();
                crate::sample::top(scores, SEEDS as usize)
            })
    });
    (top, logits.to_vec())
}

fn bit_scores(top: [Vec<Candidate>; 2]) -> [Vec<(u32, u32)>; 2] {
    top.map(|lane| {
        lane.into_iter()
            .map(|(id, score)| (id, score.to_bits()))
            .collect()
    })
}

fn one_pair(
    model: &mut NativeModel,
    params: Option<Params>,
    filtered: bool,
) -> ([Vec<u32>; 2], usize) {
    for lane in 0..2 {
        model.reset_sequence(lane).unwrap();
    }
    model.set_sampling(params).unwrap();
    let dense_owner = if filtered {
        None
    } else {
        model.paired_sampling.take()
    };
    let before = model.metal_allocated_bytes();
    TEST_STEPS.set(0);
    let screened = model.pair_optimization_counts().2;
    let mut reply = [vec![], vec![]];
    let prompts = [
        [248044, 198, 257, 18232, 220, 320],
        [248044, 198, 1970, 558, 31, 220],
    ];
    for (lane, prompt) in prompts.iter().enumerate() {
        model.select(lane).unwrap();
        reply[lane].push(model.greedy(prompt).unwrap());
    }
    assert_eq!(TEST_STEPS.get(), 0, "prefill must use the original scorer");
    for j in 0..12 {
        let order = if j % 2 == 0 { [0, 1] } else { [1, 0] };
        let next = model
            .step_sequences(&order.map(|s| (s, *reply[s].last().unwrap())))
            .unwrap();
        for (s, id) in order.into_iter().zip(next) {
            reply[s].push(id);
        }
    }
    model
        .step_sequences(&[(1, *reply[1].last().unwrap())])
        .unwrap();
    assert_eq!(
        [model.position_of(0), model.position_of(1)],
        [Some(18), Some(19)]
    );
    assert_eq!(model.metal_allocated_bytes(), before);
    if !filtered {
        model.paired_sampling = dense_owner;
    }
    assert_eq!(
        model.pair_optimization_counts().2 - screened,
        TEST_STEPS.get()
    );
    (reply, TEST_STEPS.get())
}

#[test]
#[ignore = "requires the supported local GGUF, M5 Pro, and exclusive GPU access"]
fn production_pair_uses_prepared_sampler_and_keeps_exact_ids_and_scores() {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load_sequences(BufReader::new(file), len, 128, 2).unwrap();
    model.enable_speculation().unwrap();
    let before = model.metal_allocated_bytes();
    let handles = model.handles.len();
    assert!(!model.prepare_paired_sampling());
    assert_eq!(model.metal_allocated_bytes(), before);
    assert_eq!(model.handles.len(), handles);

    model.set_sampling(Some(Params::recommended(10))).unwrap();
    assert!(
        model.paired_sampling.is_some(),
        "Recommended paired sampling prepares the fifth plane automatically"
    );
    assert!(model.prepare_paired_sampling());
    let after = model.metal_allocated_bytes();
    assert!(after >= before + SIDE_BYTES as u64);
    assert_eq!(model.handles.len(), handles + 1);
    assert!(model.prepare_paired_sampling());
    assert_eq!(model.metal_allocated_bytes(), after);
    assert_eq!(
        [model.position_of(0), model.position_of(1)],
        [Some(0), Some(0)]
    );
    for params in [
        None,
        Some(Params {
            presence_penalty: 0.25,
            ..Params::recommended(99)
        }),
        Some(Params::recommended(0)),
        Some(Params::recommended(u64::MAX)),
    ] {
        let (original, calls) = one_pair(&mut model, params, false);
        assert_eq!(calls, 0);
        let original_state = state(&mut model);
        let (option, calls) = one_pair(&mut model, params, true);
        assert_eq!(calls, if eligible(params) { 12 } else { 0 });
        assert_eq!(option, original);
        assert!(original_state == state(&mut model));
    }

    // Use real model weights on two boundary cases. Identical zero rows
    // require ID tie ordering. A finite input outside the norm guard must
    // score both full columns. In both cases the one command writes every
    // logit, and ordered top candidates match the full path bit for bit.
    let first = model.speculation.as_ref().unwrap().scratch.final_row(0);
    let scratch = model.speculation.as_ref().unwrap()._buffer.0;
    for outside_norm_guard in [false, true] {
        let mut bytes = vec![0; 2 * WIDTH as usize * 4];
        if outside_norm_guard {
            bytes[..4].copy_from_slice(&70000.0_f32.to_le_bytes());
        }
        let dest = unsafe { lwie_metal_buffer_range(scratch, first.byte_offset, bytes.len()) };
        assert!(!dest.is_null());
        unsafe { slice::from_raw_parts_mut(dest, bytes.len()) }.copy_from_slice(&bytes);
        let (control, dense_logits) = scores(&model, false);
        let (screens, screened_logits) = scores(&model, true);
        assert_eq!(bit_scores(screens), bit_scores(control));
        assert_eq!(screened_logits, dense_logits);
    }
}

#[test]
#[ignore = "requires OmniCoder on Metal and exclusive machine access"]
fn pair_defaults_follow_both_setup_orders_and_explicit_controls() {
    use crate::native_model::sequences::PairOptions;
    for enabled in [false, true] {
        let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
        let len = file.metadata().unwrap().len();
        let mut model = NativeModel::load_sequences(BufReader::new(file), len, 128, 2).unwrap();
        assert_eq!(model.pair_options(), PairOptions::default());
        let opts = PairOptions {
            first_projection_cache: enabled,
            five_bit_vocabulary: enabled,
        };
        model.set_pair_options(opts).unwrap();
        model.set_sampling(Some(Params::recommended(10))).unwrap();
        assert!(model.paired_sampling.is_none());
        model.enable_speculation().unwrap();
        assert_eq!(model.paired_sampling.is_some(), enabled);
        assert!(model.set_pair_options(opts).is_err());
        assert_eq!(model.pair_options(), opts);
        assert_eq!(model.pair_optimization_counts(), (0, 0, 0));
    }
}

#[test]
fn single_sequence_uses_ordinary_selection_and_projection() {
    use crate::native_model::sequences::PairOptions;
    assert_eq!(
        PairOptions::for_session(1).unwrap(),
        PairOptions {
            first_projection_cache: false,
            five_bit_vocabulary: false
        }
    );
}

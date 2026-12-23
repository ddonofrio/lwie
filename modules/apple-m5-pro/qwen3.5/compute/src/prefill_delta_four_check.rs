use std::{env, fs, fs::File, io::BufReader};

use super::*;
use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};

fn snapshot(model: &mut NativeModel, kept: usize) -> Vec<Vec<u8>> {
    let mut result = Vec::new();
    for stored in model.bindings.workspace.persistent().to_vec() {
        match stored {
            Persistent::Recurrent { history, state } => {
                for range in [history, state] {
                    result.push(
                        buffer_bytes(&mut model.buffers, range.start, range.byte_len)
                            .unwrap()
                            .to_vec(),
                    );
                }
            }
            Persistent::Attention { key, value } => {
                for range in [key, value] {
                    result.push(
                        buffer_bytes(&mut model.buffers, range.start, kept * KV_SLOT_BYTES)
                            .unwrap()
                            .to_vec(),
                    );
                }
            }
        }
    }
    result.push(
        buffer_bytes(
            &mut model.buffers,
            model.bindings.workspace.output().logits,
            VOCABULARY as usize * 4,
        )
        .unwrap()
        .to_vec(),
    );
    result
}

#[test]
#[ignore = "real native prefill on M5 Pro, requires the pinned model and exclusive GPU"]
fn dedicated_four_row_prefill_preserves_pair_readiness_carry_and_tails() {
    const OFFSET: usize = 17;
    const LARGEST: usize = 6145;
    let input = fs::read_to_string(env::var_os("LWIE_TEST_PROMPT_IDS").unwrap()).unwrap();
    let ids = input
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .take(LARGEST + OFFSET)
        .map(|id| id.trim().parse().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(ids.len(), LARGEST + OFFSET);
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model =
        NativeModel::load_sequences(BufReader::new(file), len, LARGEST + OFFSET + 3, 2).unwrap();
    model.enable_speculation().unwrap();
    env::set_var("LWIE_PREFILL_WIDTH", "2048");
    model.set_fp16_prefill(true).unwrap();
    assert!(model.pipelines.supports_half_delta_four());
    assert!(model.prepare_plain_pair().unwrap());
    assert_eq!(
        [model.position_of(0), model.position_of(1)],
        [Some(0), Some(0)]
    );
    let ready_metal = model.metal_allocated_bytes();
    for (width, offset, n, half, counts) in [
        ("2048", OFFSET, 2305, true, [(48, 0), (24, 24)]),
        ("2048", 0, 1025, true, [(24, 0), (24, 0)]),
        ("2048", 0, 129, true, [(0, 0), (0, 0)]),
        ("4096", OFFSET, LARGEST, true, [(48, 0), (48, 0)]),
        ("2048", 0, 385, false, [(0, 0), (0, 0)]),
    ] {
        env::set_var("LWIE_PREFILL_WIDTH", width);
        model.set_fp16_prefill(half).unwrap();
        let delta = model.pipelines.exchange_half_delta_four(None).unwrap();
        let run = |model: &mut NativeModel, ready: bool, want| {
            model.reset().unwrap();
            if offset != 0 {
                model.greedy(&ids[..offset]).unwrap();
            }
            hybrid::DELTA_ROUTES.set((0, 0));
            let first = model.greedy(&ids[offset..offset + n]).unwrap();
            assert_eq!(model.position(), offset + n);
            assert_eq!(hybrid::DELTA_ROUTES.get(), want, "{width} {offset}+{n}");
            // An unavailable pipeline must stay unavailable across a full block.
            assert_eq!(model.pipelines.supports_half_delta_four(), ready);
            let current = model.metal_allocated_bytes();
            let bytes = snapshot(model, offset + n);
            let next = model.greedy(&[first]).unwrap();
            println!("P29_LANDING width={width} offset={offset} inputs={n} half={half} available={ready} routes={want:?} metal={current} ids={:?}", [first, next]);
            (first, next, current, bytes)
        };
        let r2 = run(&mut model, false, counts[0]);
        assert!(model
            .pipelines
            .exchange_half_delta_four(Some(delta))
            .is_none());
        let r4 = run(&mut model, true, counts[1]);
        assert_eq!((r2.0, r2.1, r2.2), (r4.0, r4.1, r4.2));
        if width == "2048" && offset == OFFSET && n == 2305 {
            assert_eq!(r4.2, ready_metal);
        }
        assert!(
            r2.3 == r4.3,
            "prefill state/logits differ at {width} {offset}+{n}"
        );
    }
    env::remove_var("LWIE_PREFILL_WIDTH");
}

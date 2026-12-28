//! Device check: a prompt that works at the ends of the K/V caches leaves the
//! bits of one with buffers of its own.
use super::*;
use std::{env, fs::File, io::BufReader};
use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};

/// Room for the pieces of 96 MiB after the longest prompt.
const CAPACITY: usize = 65_536;

fn live(model: &mut NativeModel, positions: usize) -> Vec<Vec<u8>> {
    let mut ranges: Vec<_> = model.bindings.workspace.persistent().iter().flat_map(|p| match *p {
        Persistent::Recurrent { history, state } => [(history.start, history.byte_len), (state.start, state.byte_len)],
        Persistent::Attention { key, value } => [key, value].map(|r| (r.start, positions * KV_SLOT_BYTES)),
    }).collect();
    ranges.push((model.bindings.workspace.output().logits, VOCABULARY as usize * 4));
    ranges.into_iter().map(|(start, len)| buffer_bytes(&mut model.buffers, start, len).unwrap().to_vec()).collect()
}

#[test]
#[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
fn a_prompt_at_the_ends_of_the_caches_leaves_the_same_bits() {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let bpe = crate::bpe::ByteBpe::from_gguf(gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
    let code = crate::text::encode(&bpe, include_str!("../tests/fixtures/python_decode_3000.py")).unwrap();
    let ids: Vec<u32> = code.iter().copied().cycle().take(12_000).collect();
    let mut model = NativeModel::load(reader, size, CAPACITY).unwrap();
    model.enable_speculation().unwrap();
    let mut head = mtp::MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head")).unwrap();
    model.set_fp16_prefill(true).unwrap();
    for n in [40, 300, 700, 1_100, 3_000, 10_000] {
        for blocks in [0, 1, 8] {
            for feed in [false, true] {
                if feed && (n > 3_000 || blocks == 1) { continue; }
                model.set_shared_prompt_blocks(blocks).unwrap();
                let mut run = |separate: bool| {
                    if separate { env::set_var("LWIE_TEST_SEPARATE_PREFILL", "1") } else { env::remove_var("LWIE_TEST_SEPARATE_PREFILL") }
                    model.reset().unwrap();
                    let first = if feed { mtp::prefill_with_head(&mut model, &mut head, &ids[..n]) } else { model.greedy(&ids[..n]) }.unwrap();
                    let held = model.blocked_prefill.as_ref().map_or(0, |b| b.bytes);
                    assert_eq!(held > 0, separate, "{n}");
                    let state = live(&mut model, n);
                    let mut reply = vec![first];
                    while reply.len() < 16 { reply.push(model.greedy(&reply[reply.len() - 1..]).unwrap()); }
                    (state, reply)
                };
                let (own, ends) = (run(true), run(false));
                assert!(own.0.iter().zip(&ends.0).all(|(a, b)| a == b), "state after {n} IDs in {blocks} blocks, fed={feed}");
                assert_eq!(own.1, ends.1, "reply after {n} IDs in {blocks} blocks, fed={feed}");
                println!("SPACE n={n} blocks={blocks} fed={feed} equal");
            }
        }
    }
    env::remove_var("LWIE_TEST_SEPARATE_PREFILL");
    // A second request resumes a prefix whose prompt worked after its slots.
    model.set_shared_prompt_blocks(0).unwrap();
    model.set_prefix_snapshots(3).unwrap();
    model.begin(&ids[..9_000], &[]).unwrap();
    model.prompt(&ids[..9_000]).unwrap();
    assert_eq!(model.begin(&ids[..11_000], &[]).unwrap(), 8_192);
    let resumed = (model.prompt(&ids[..11_000]).unwrap(), live(&mut model, 11_000));
    model.start_afresh().unwrap();
    model.set_prefix_snapshots(0).unwrap();
    let whole = (model.greedy(&ids[..11_000]).unwrap(), live(&mut model, 11_000));
    assert!(resumed == whole, "a resumed prompt");
}

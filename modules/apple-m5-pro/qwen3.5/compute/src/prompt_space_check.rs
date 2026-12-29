//! Device check: a prompt that works at the ends of the K/V caches leaves the
//! bits of one with buffers of its own.
use super::*;
use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};
use std::{env, fs::File, io::BufReader};

/// Room for the pieces of 96 MiB after the longest prompt.
const CAPACITY: usize = 65_536;

fn live(model: &mut NativeModel, positions: usize) -> Vec<Vec<u8>> {
    let mut ranges: Vec<_> = model
        .bindings
        .workspace
        .persistent()
        .iter()
        .flat_map(|p| match *p {
            Persistent::Recurrent { history, state } => [
                (history.start, history.byte_len),
                (state.start, state.byte_len),
            ],
            Persistent::Attention { key, value } => {
                [key, value].map(|r| (r.start, positions * KV_SLOT_BYTES))
            }
        })
        .collect();
    ranges.push((
        model.bindings.workspace.output().logits,
        VOCABULARY as usize * 4,
    ));
    ranges
        .into_iter()
        .map(|(start, len)| {
            buffer_bytes(&mut model.buffers, start, len)
                .unwrap()
                .to_vec()
        })
        .collect()
}

/// The state and the reply after the first `n` of `ids`, with a buffer of its
/// own or at the ends of the caches, and the bytes of the buffer held.
fn answer(
    model: &mut NativeModel,
    head: Option<&mut mtp::MtpHead>,
    ids: &[u32],
    separate: bool,
) -> (Vec<Vec<u8>>, Vec<u32>, usize) {
    if separate {
        env::set_var("LWIE_TEST_SEPARATE_PREFILL", "1")
    } else {
        env::remove_var("LWIE_TEST_SEPARATE_PREFILL")
    }
    model.reset().unwrap();
    let first = match head {
        Some(head) => mtp::prefill_with_head(model, head, ids),
        None => model.greedy(ids),
    }
    .unwrap();
    env::remove_var("LWIE_TEST_SEPARATE_PREFILL");
    let held = model.blocked_prefill.as_ref().map_or(0, |b| b.bytes);
    let state = live(model, ids.len());
    let mut reply = vec![first];
    while reply.len() < 16 {
        reply.push(model.greedy(&reply[reply.len() - 1..]).unwrap());
    }
    (state, reply, held)
}

/// The model with room for `capacity` positions, and 12,000 IDs of code.
fn load(capacity: usize) -> (NativeModel, Vec<u32>) {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let bpe =
        crate::bpe::ByteBpe::from_gguf(gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
    let code = crate::text::encode(
        &bpe,
        include_str!("../tests/fixtures/python_decode_3000.py"),
    )
    .unwrap();
    let ids = code.iter().copied().cycle().take(12_000).collect();
    let mut model = NativeModel::load(reader, size, capacity).unwrap();
    model.enable_speculation().unwrap();
    model.set_fp16_prefill(true).unwrap();
    (model, ids)
}

/// A context whose ends hold the smaller pieces only: the rest of the work
/// space, the staging and the shared weights are in buffers.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn a_prompt_with_room_for_some_pieces_leaves_the_same_bits() {
    let (mut model, ids) = load(32_768);
    for blocks in [0, 1, 8] {
        model.set_shared_prompt_blocks(blocks).unwrap();
        // Its buffer is the smaller one, and the larger one stays.
        let ends = answer(&mut model, None, &ids[..10_000], false);
        let own = answer(&mut model, None, &ids[..10_000], true);
        assert!(
            ends.2 > 0 && (blocks != 0 || ends.2 < own.2),
            "{} of {}",
            ends.2,
            own.2
        );
        assert!(own.0 == ends.0, "state in {blocks} blocks");
        assert_eq!(own.1, ends.1, "reply in {blocks} blocks");
        println!(
            "SPACE part blocks={blocks} held={} of {} equal",
            ends.2, own.2
        );
    }
}

#[test]
#[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
fn a_prompt_at_the_ends_of_the_caches_leaves_the_same_bits() {
    let (mut model, ids) = load(CAPACITY);
    let mut head = mtp::MtpHead::load(
        &model,
        env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head"),
    )
    .unwrap();
    for n in [40, 300, 700, 1_100, 3_000, 10_000] {
        for blocks in [0, 1, 8] {
            for feed in [false, true] {
                if feed && (n > 3_000 || blocks == 1) {
                    continue;
                }
                model.set_shared_prompt_blocks(blocks).unwrap();
                let own = answer(&mut model, feed.then_some(&mut head), &ids[..n], true);
                let ends = answer(&mut model, feed.then_some(&mut head), &ids[..n], false);
                assert!(own.2 > 0 && ends.2 == 0, "{n}");
                assert!(
                    own.0 == ends.0,
                    "state after {n} IDs in {blocks} blocks, fed={feed}"
                );
                assert_eq!(
                    own.1, ends.1,
                    "reply after {n} IDs in {blocks} blocks, fed={feed}"
                );
                println!("SPACE n={n} blocks={blocks} fed={feed} equal");
            }
        }
    }
    // A second request resumes a prefix whose prompt worked after its slots.
    model.set_shared_prompt_blocks(0).unwrap();
    model.set_prefix_snapshots(3).unwrap();
    model.begin(&ids[..9_000], &[]).unwrap();
    model.prompt(&ids[..9_000]).unwrap();
    assert_eq!(model.begin(&ids[..11_000], &[]).unwrap(), 8_192);
    let resumed = (
        model.prompt(&ids[..11_000]).unwrap(),
        live(&mut model, 11_000),
    );
    model.start_afresh().unwrap();
    model.set_prefix_snapshots(0).unwrap();
    let whole = (
        model.greedy(&ids[..11_000]).unwrap(),
        live(&mut model, 11_000),
    );
    assert!(resumed == whole, "a resumed prompt");
}

/// A prompt past the room of its context runs in stretches: 14,336 positions
/// as usual, then narrower blocks with the tensors in parts.
#[test]
#[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
fn a_prompt_in_stretches_leaves_the_same_bits() {
    let (mut model, ids) = load(CAPACITY);
    let ids: Vec<_> = ids.iter().copied().cycle().take(27_000).collect();
    let mut head = mtp::MtpHead::load(
        &model,
        env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head"),
    )
    .unwrap();
    for (n, blocks, feed) in [
        (20_000, 8, false),
        (24_003, 8, false),
        (24_003, 1, false),
        (27_000, 0, false),
        (27_000, 8, true),
    ] {
        model.set_shared_prompt_blocks(blocks).unwrap();
        let own = answer(&mut model, feed.then_some(&mut head), &ids[..n], true);
        let list = model_stretches(&mut model, n);
        assert!(list.len() > 1, "{n}");
        let ends = answer(&mut model, feed.then_some(&mut head), &ids[..n], false);
        let differ: Vec<_> = own
            .0
            .iter()
            .zip(&ends.0)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, _)| i)
            .collect();
        println!("SPACE stretches n={n} blocks={blocks} fed={feed} {list:?} differ={differ:?} replies equal={}", own.1 == ends.1);
        assert!(differ.is_empty() && own.1 == ends.1);
    }
    // A second request resumes inside the second stretch.
    model.set_shared_prompt_blocks(8).unwrap();
    model.set_prefix_snapshots(3).unwrap();
    model.begin(&ids[..18_000], &[]).unwrap();
    model.prompt(&ids[..18_000]).unwrap();
    let skip = model.begin(&ids[..24_003], &[]).unwrap();
    assert_eq!(skip, 16_384);
    let resumed = (
        model.prompt(&ids[..24_003]).unwrap(),
        live(&mut model, 24_003),
    );
    model.start_afresh().unwrap();
    model.set_prefix_snapshots(0).unwrap();
    let whole = (
        model.greedy(&ids[..24_003]).unwrap(),
        live(&mut model, 24_003),
    );
    assert!(resumed == whole, "a resumed prompt");
    println!("SPACE stretches resumed at {skip} equal");
}

/// Every kind of stretch, near the end of the longest context: blocks of 1,024
/// and 512, and the last ones without room for a group.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn a_prompt_near_the_end_of_the_context_leaves_the_same_bits() {
    let (mut model, ids) = load(131_072);
    let ids: Vec<_> = ids.iter().copied().cycle().take(124_003).collect();
    let list = model_stretches(&mut model, ids.len());
    let ends = answer(&mut model, None, &ids, false);
    let own = answer(&mut model, None, &ids, true);
    let differ: Vec<_> = own
        .0
        .iter()
        .zip(&ends.0)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i)
        .collect();
    println!(
        "SPACE stretches n={} {list:?} differ={differ:?} replies equal={}",
        ids.len(),
        own.1 == ends.1
    );
    assert!(
        list.iter().any(|s| s.1 == 1_024)
            && list.iter().any(|s| s.1 == 512 && s.2 > 1)
            && list.iter().any(|s| s.2 == 1)
    );
    assert!(differ.is_empty() && own.1 == ends.1);
}

/// End, width and blocks of each stretch of a prompt of `n` IDs.
fn model_stretches(model: &mut NativeModel, n: usize) -> Vec<(usize, usize, usize)> {
    let wide = model.blocked_wide_width(n).unwrap();
    model.plan_blocked_prefill(wide, false).unwrap();
    model
        .stretches(n, n)
        .iter()
        .map(|s| (s.end, s.width, s.count))
        .collect()
}

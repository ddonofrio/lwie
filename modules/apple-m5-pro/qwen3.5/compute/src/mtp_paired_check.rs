use super::*;
use std::env;

#[derive(Debug, PartialEq, Eq)]
struct LaneSnapshot {
    drafts: Vec<u32>,
    pending: Vec<u8>,
    hidden: Vec<u8>,
    scores: Vec<u8>,
    key: Vec<u8>,
    value: Vec<u8>,
}

fn snapshots(
    model: &mut NativeModel,
    head: &mut MtpHead,
    kept: &[usize],
    drafts: &[usize],
) -> Vec<LaneSnapshot> {
    (0..kept.len())
        .map(|s| {
            head.select(s).unwrap();
            let k = *head.plan.work();
            let draft_ids = head.read_drafts(drafts[s]).unwrap().swap_remove(0);
            let pending = head.pending_row().unwrap();
            let hidden = buffer_bytes(&mut head.buffers, k.hidden_out, WIDTH_BYTES)
                .unwrap()
                .to_vec();
            let cache_bytes = (kept[s] + drafts[s]) * crate::attention_inputs::KV_SLOT_BYTES;
            let key = buffer_bytes(&mut head.buffers, k.key_cache, cache_bytes)
                .unwrap()
                .to_vec();
            let value = buffer_bytes(&mut head.buffers, k.value_cache, cache_bytes)
                .unwrap()
                .to_vec();
            let handles = head.table(model);
            let base = model.handles.len();
            let command = Pending::begin(&model.queue).unwrap();
            {
                let mut e = unsafe {
                    MetalEncoder::new(command.encoder.0, &model.pipelines, &handles).unwrap()
                };
                head.encode_vocab(
                    &mut e,
                    &model.bindings,
                    base,
                    0,
                    head.token_slot(base, 0, MAX_DRAFT - 1),
                    false,
                )
                .unwrap();
            }
            command.finish().unwrap();
            let rows = if head.subset.full || head.subset.ids.is_empty() {
                VOCABULARY as usize
            } else {
                head.subset.ids.len().div_ceil(4) * 4
            };
            let partial = MtpHead::at(model.bindings.vocab_prune.unwrap(), prune::PARTIAL);
            let scores = buffer_bytes(&mut model.buffers, partial, rows * 4)
                .unwrap()
                .to_vec();
            LaneSnapshot {
                drafts: draft_ids,
                pending,
                hidden,
                scores,
                key,
                value,
            }
        })
        .collect()
}

fn restore_chain_fixture(
    model: &mut NativeModel,
    head: &mut MtpHead,
    docs: &[Vec<u8>],
    origins: &[usize],
    context: bool,
    fallback: Option<usize>,
) {
    for s in 0..origins.len() {
        head.select(s).unwrap();
        head.reset(origins[s]).unwrap();
        head.set_pending_row(&docs[s]).unwrap();
        if context {
            let ids: Vec<u32> = (17000 + (s as u32) * 15000..17800 + (s as u32) * 15000)
                .step_by(s + 2)
                .collect();
            head.start_vocab(model, &ids).unwrap();
            if fallback == Some(s) {
                head.subset.full = true;
            }
        }
    }
    let spec = &model.speculation.as_ref().unwrap().scratch;
    for (i, row) in docs.iter().skip(origins.len()).enumerate() {
        let address = spec.final_row(i);
        let raw = unsafe {
            lwie_metal_buffer_range(
                model.handles[address.buffer],
                address.byte_offset,
                WIDTH_BYTES,
            )
        };
        assert!(!raw.is_null());
        unsafe { slice::from_raw_parts_mut(raw, WIDTH_BYTES) }.copy_from_slice(row);
    }
}

fn draft_chain(
    model: &NativeModel,
    head: &mut MtpHead,
    origins: &[usize],
    kept: &[&[u32]],
    counts: &[usize],
    joint: bool,
) {
    let handles = head.table(model);
    let base = model.handles.len();
    let spec = &model.speculation.as_ref().unwrap().scratch;
    let anchors = [933, 2789, 40, 11_000, 512, 77, 30_001, 9];
    let command = Pending::begin(&model.queue).unwrap();
    {
        let mut e =
            unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles).unwrap() };
        // Two sequences share the drafts, and more share the catch-up too.
        let paired = joint && origins.len() == 2;
        let mut column = 0;
        let mut group = Vec::new();
        for s in 0..origins.len() {
            head.select(s).unwrap();
            if joint && !paired {
                group.push(GroupTail {
                    sequence: s,
                    start: origins[s],
                    column,
                    kept: kept[s],
                    anchor: anchors[s],
                    depth: counts[s],
                    reuse_anchor: false,
                });
            } else {
                head.encode_lane_tail(
                    &mut e,
                    &model.bindings,
                    base,
                    spec,
                    origins[s],
                    column,
                    kept[s],
                    anchors[s],
                    if paired { 0 } else { counts[s] },
                    false,
                    false,
                )
                .unwrap();
            }
            column += kept[s].len();
        }
        if paired {
            let lanes = std::array::from_fn(|s| DraftLane {
                sequence: s,
                position: origins[s] + kept[s].len(),
                anchor: anchors[s],
                length: counts[s],
            });
            head.encode_paired_drafts(&mut e, &model.bindings, base, spec, lanes, false)
                .unwrap();
        } else if joint {
            head.encode_group_tails(&mut e, &model.bindings, base, spec, &group, false, false)
                .unwrap();
        }
    }
    command.finish().unwrap();
}

#[test]
#[ignore = "loads the actual head and compares fixed-input draft chains"]
fn d02_paired_draft_tails_keep_lanes_independent_after_unequal_verdicts() {
    joint_tails_match_lanes_alone(
        &[4096, 4127],
        &[
            (&[&[], &[]], &[1, 1], None),
            (&[&[], &[]], &[7, 1], None),
            (&[&[101], &[700, 701, 702]], &[4, 2], None),
            (&[&[302, 909, 20071], &[481]], &[2, 4], Some(0)),
            (&[&[608, 942], &[3050, 773]], &[4, 4], Some(1)),
        ],
    );
}

/// The exact products of a group give each sequence the bits of its own tail:
/// drafts, caches, pending rows and scores, whatever each keeps and drafts.
#[test]
#[ignore = "loads the actual head and compares fixed-input draft chains"]
fn group_tails_of_eight_sequences_match_each_sequence_alone() {
    joint_tails_match_lanes_alone(
        &[4096, 4127, 4100, 4111, 4096, 4099, 4120, 4130],
        &[
            (&[&[], &[], &[], &[], &[], &[], &[], &[]], &[1; 8], None),
            (
                &[
                    &[101, 5],
                    &[700, 701],
                    &[9, 10],
                    &[11, 12],
                    &[13, 14],
                    &[15, 16],
                    &[17, 18],
                    &[19, 20],
                ],
                &[1; 8],
                None,
            ),
            // Five and six columns, at their own width.
            (
                &[&[101], &[700, 701], &[9], &[], &[13], &[], &[], &[]],
                &[1, 1, 1, 1, 1, 0, 0, 0],
                None,
            ),
            (
                &[&[101], &[700, 701], &[9, 10], &[11], &[], &[], &[], &[]],
                &[2, 1, 1, 1, 1, 1, 0, 0],
                None,
            ),
            (
                &[
                    &[101],
                    &[700, 701],
                    &[9],
                    &[],
                    &[13, 14, 21, 22],
                    &[15],
                    &[17, 18],
                    &[19],
                ],
                &[4, 0, 2, 1, 7, 1, 0, 3],
                Some(4),
            ),
            (
                &[
                    &[101],
                    &[700, 701],
                    &[9],
                    &[],
                    &[13, 14],
                    &[15],
                    &[17, 18],
                    &[19],
                ],
                &[0, 3, 0, 0, 0, 1, 0, 0],
                None,
            ),
        ],
    );
}

/// What each sequence kept, how many tokens it drafts, and the one that
/// drafts over the full vocabulary.
type TailCase<'a> = (&'a [&'a [u32]], &'a [usize], Option<usize>);

fn joint_tails_match_lanes_alone(origins: &[usize], cases: &[TailCase<'_>]) {
    let path = env::var_os("LWIE_TEST_GGUF").expect("point at the OmniCoder trunk");
    let file = File::open(path).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model =
        NativeModel::load_sequences(io::BufReader::new(file), len, 8192, origins.len()).unwrap();
    model.enable_speculation().unwrap();
    let mut head = MtpHead::load(
        &model,
        env::var_os("LWIE_MTP_GGUF").expect("point at the official Q8_0 head"),
    )
    .unwrap();
    let docs: Vec<_> = (0..origins.len() as u64 + 16.min(origins.len() as u64 * 2))
        .map(|row| {
            let mut seed = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(row + 1);
            let values = (0..WIDTH).flat_map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let unit = (seed >> 40) as f32 * (1.0 / (1 << 24) as f32);
                (unit * 2.0 - 1.0).to_le_bytes()
            });
            values.collect()
        })
        .collect();
    head.set_variants(&[DraftVocab::Context(16384)]).unwrap();
    for (case, &(retained, counts, fallback)) in cases.iter().enumerate() {
        let kept: Vec<usize> = retained.iter().map(|ids| ids.len()).collect();
        restore_chain_fixture(&mut model, &mut head, &docs, origins, true, fallback);
        draft_chain(&model, &mut head, origins, retained, counts, false);
        let reference = snapshots(&mut model, &mut head, &kept, counts);
        restore_chain_fixture(&mut model, &mut head, &docs, origins, true, fallback);
        draft_chain(&model, &mut head, origins, retained, counts, true);
        let got = snapshots(&mut model, &mut head, &kept, counts);
        for lane in 0..origins.len() {
            assert_eq!(
                reference[lane].drafts, got[lane].drafts,
                "draft IDs case {case}, lane {lane}"
            );
            assert!(
                reference[lane].pending == got[lane].pending,
                "pending row case {case}, lane {lane}"
            );
            assert!(
                reference[lane].hidden == got[lane].hidden,
                "hidden row case {case}, lane {lane}"
            );
            assert!(
                reference[lane].scores == got[lane].scores,
                "draft vocabulary scores case {case}, lane {lane}"
            );
            assert!(
                reference[lane].key == got[lane].key,
                "key cache case {case}, lane {lane}"
            );
            assert!(
                reference[lane].value == got[lane].value,
                "value cache case {case}, lane {lane}"
            );
        }
        println!("D02_CHAIN_EXACT case={case} kept={kept:?} drafted={counts:?} fallback={fallback:?} lanes={}", origins.len());
    }
}

#[cfg(all(feature = "sampling", feature = "prefill-fp16"))]
#[test]
#[ignore = "loads the model and checks two short seeded requests through the actual joint path"]
fn d02_seeded_joint_generation_retains_plain_id_sequences() {
    use crate::{bpe::ByteBpe, text};
    let mut file = io::BufReader::new(File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap());
    let len = file.get_ref().metadata().unwrap().len();
    let bpe = ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut file, len).unwrap()).unwrap();
    let ids = [
        text::encode(
            &bpe,
            include_str!("../tests/fixtures/python_decode_3000.py"),
        )
        .unwrap(),
        text::encode(
            &bpe,
            include_str!("../tests/fixtures/quijote_deep_3000.txt"),
        )
        .unwrap(),
    ];
    let prompts = [&ids[0][..321], &ids[1][..477]];
    let mut model = NativeModel::load_sequences(file, len, 640, 2).unwrap();
    model.enable_speculation().unwrap();
    // The passes of this check have to keep the bits of plain steps.
    model.set_matrix_products(false).unwrap();
    model.set_fp16_prefill(true).unwrap();
    let params = crate::sample::Params::recommended(20261219);
    model.set_sampling(Some(params)).unwrap();
    let counts = [48, 37];
    let plain = super::super::sequences::generate(&mut model, &prompts, &counts, u32::MAX).unwrap();
    model.set_sampling(Some(params)).unwrap();
    let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap()).unwrap();
    head.set_variants(&[DraftVocab::Context(16384)]).unwrap();
    let got = super::super::sequences::generate_speculative(
        &mut model,
        &prompts,
        &counts,
        u32::MAX,
        Some(&mut head),
    )
    .unwrap();
    assert!(got.head.iter().all(|lane| lane.1 > 0));
    for lane in 0..2 {
        assert_eq!(got.drafted[lane], got.head[lane].1);
        assert_eq!(plain.sequences[lane].output.len(), counts[lane]);
        assert_eq!(
            plain.sequences[lane].output, got.joint.sequences[lane].output,
            "seeded lane {lane}"
        );
    }
    println!(
        "D02_SEEDED lanes=2 counts={counts:?} drafted={:?} carried={:?}",
        got.drafted, got.head
    );
}

/// Grow a context vocabulary to eight rows, then start a shorter request
/// in the same head. The last row still wins if stale rows participate.
#[test]
#[ignore = "loads OmniCoder and the Q8_0 head and requires exclusive GPU access"]
fn context_drafts_exclude_padding_left_by_a_previous_request() {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load_sequences(io::BufReader::new(file), len, 128, 2).unwrap();
    let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap()).unwrap();
    head.set_variants(&[DraftVocab::Context(4)]).unwrap();
    let extra = [417, 1026, 1167, 2222];
    head.start_vocab(&mut model, &extra).unwrap();
    let work = *head.plan.work();
    let row = MtpHead::at(work.vocab_rows, 7 * head::HIGH_ROW_BYTES);
    let high = buffer_bytes(&mut head.buffers, row, head::HIGH_ROW_BYTES)
        .unwrap()
        .to_vec();
    let hidden = buffer_bytes(&mut head.buffers, work.hidden_out, WIDTH_BYTES).unwrap();
    for (i, dst) in hidden.chunks_exact_mut(4).enumerate() {
        let q = (high[i / 32 * 18 + 2 + i % 32 / 2] >> (4 * (i % 2))) & 15;
        dst.copy_from_slice(&(f32::from(q) * 16.0 - 120.5).to_le_bytes());
    }
    for n in [4, 1, 2, 3, 4] {
        head.start_vocab(&mut model, &extra[..n]).unwrap();
        let base = model.handles.len();
        let handles = head.table(&model);
        let command = Pending::begin(&model.queue).unwrap();
        {
            let mut e = unsafe {
                MetalEncoder::new(command.encoder.0, &model.pipelines, &handles).unwrap()
            };
            head.encode_vocab(
                &mut e,
                &model.bindings,
                base,
                0,
                head.token_slot(base, 0, 0),
                false,
            )
            .unwrap();
        }
        command.finish().unwrap();
        let id = head.read_drafts(1).unwrap()[0][0];
        if n == 4 {
            assert_eq!(id, extra[3], "fixture must make the last real row win");
        }
        assert!(
            head.subset.holds(id),
            "ID {id} outside the {} live rows",
            4 + n
        );
        let scores = MtpHead::at(model.bindings.vocab_prune.unwrap(), prune::PARTIAL);
        let live = buffer_bytes(&mut model.buffers, scores, (4 + n) * 4)
            .unwrap()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        let winner = crate::output::reference_greedy(&live).unwrap() as usize;
        assert_eq!(id, head.subset.ids[winner]);
    }
}

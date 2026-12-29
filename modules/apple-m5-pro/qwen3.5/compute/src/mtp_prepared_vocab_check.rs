use super::*;

#[test]
fn prepared_vocab_has_an_explicit_optional_setup_entry() {
    let _: fn(&mut MtpHead, &mut NativeModel) -> bool = MtpHead::prepare_vocab_scoring;
    let _: fn(&MtpHead, &NativeModel) -> bool = MtpHead::uses_prepared_vocab;
}

#[cfg(feature = "kv-fp16")]
mod real_model {
    use super::*;
    use std::{env, io::BufReader, time::Instant};

    struct Counts<E> {
        encoder: E,
        paths: [usize; 2],
    }

    impl<E: Encoder> Encoder for Counts<E> {
        fn dispatch(
            &mut self,
            kernel: Kernel,
            groups: u32,
            threads: u32,
            buffers: &[Slice],
            inline: Option<(usize, &[u8])>,
        ) -> io::Result<()> {
            match kernel {
                Kernel::MtpHighPair => self.paths[0] += 1,
                Kernel::MtpHighSolo => self.paths[1] += 1,
                _ => (),
            }
            self.encoder
                .dispatch(kernel, groups, threads, buffers, inline)
        }

        fn buffer_barrier(&mut self) -> io::Result<()> {
            self.encoder.buffer_barrier()
        }
    }

    fn snapshot(head: &mut MtpHead) -> [Vec<Vec<u8>>; 2] {
        [0, 1].map(|s| {
            head.select(s).unwrap();
            let work = *head.plan.work();
            let cache = 4 * crate::attention_inputs::KV_SLOT_BYTES;
            [
                (work.key_cache, cache),
                (work.value_cache, cache),
                (work.pending, WIDTH_BYTES),
                (work.hidden_out, WIDTH_BYTES),
                (work.tokens, MAX_DRAFT * 4),
            ]
            .into_iter()
            .map(|(range, size)| {
                buffer_bytes(&mut head.buffers, range, size)
                    .unwrap()
                    .to_vec()
            })
            .collect()
        })
    }

    fn restore(head: &mut MtpHead, saved: &[Vec<Vec<u8>>; 2]) {
        for (s, bytes) in saved.iter().enumerate() {
            head.select(s).unwrap();
            let work = *head.plan.work();
            for (range, bytes) in [
                work.key_cache,
                work.value_cache,
                work.pending,
                work.hidden_out,
                work.tokens,
            ]
            .into_iter()
            .zip(bytes)
            {
                buffer_bytes(&mut head.buffers, range, bytes.len())
                    .unwrap()
                    .copy_from_slice(bytes);
            }
        }
    }

    fn draft(
        model: &NativeModel,
        head: &mut MtpHead,
        lanes: [DraftLane; 2],
        prepared: bool,
    ) -> ([Vec<u32>; 2], [usize; 2]) {
        let handles = head.table(model);
        let base = model.handles.len();
        let spec = &model.speculation.as_ref().unwrap().scratch;
        let command = Pending::begin(&model.queue).unwrap();
        let paths = {
            let raw = unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles) }
                .unwrap();
            let mut counted = Counts {
                encoder: raw,
                paths: [0; 2],
            };
            if lanes[1].length > 0 {
                head.encode_paired_drafts(
                    &mut counted,
                    &model.bindings,
                    base,
                    spec,
                    lanes,
                    prepared,
                )
                .unwrap();
            } else {
                let lane = lanes[0];
                head.select(lane.sequence).unwrap();
                head.encode_lane_tail(
                    &mut counted,
                    &model.bindings,
                    base,
                    spec,
                    lane.position,
                    0,
                    &[],
                    lane.anchor,
                    lane.length,
                    false,
                    prepared,
                )
                .unwrap();
            }
            counted.paths
        };
        command.finish().unwrap();
        let ids = lanes.map(|lane| {
            head.select(lane.sequence).unwrap();
            if lane.length == 0 {
                Vec::new()
            } else {
                head.read_drafts(lane.length).unwrap().swap_remove(0)
            }
        });
        (ids, paths)
    }

    fn compare(model: &NativeModel, head: &mut MtpHead, lanes: [DraftLane; 2], wanted: [usize; 2]) {
        let before = snapshot(head);
        let original = draft(model, head, lanes, false);
        assert_eq!(original.1, [0, 0]);
        let state = snapshot(head);
        restore(head, &before);
        let prepared = head.uses_prepared_vocab(model);
        let candidate = draft(model, head, lanes, prepared);
        assert_eq!(candidate, (original.0, wanted));
        assert!(
            snapshot(head) == state,
            "prepared scoring must retain each lane's full live head state"
        );
        restore(head, &before);
    }

    fn check_score_bits(model: &mut NativeModel, head: &mut MtpHead, lanes: [DraftLane; 2]) {
        let before = snapshot(head);
        let (expected_ids, paths) = draft(model, head, lanes, true);
        assert_eq!(paths, [1, 0]);
        for (s, ids) in expected_ids.iter().enumerate() {
            head.select(s).unwrap();
            let rows = head.subset.ids.len();
            let spec = model.speculation.as_mut().unwrap();
            let scores = spec.scratch.logits(s);
            assert_eq!(scores.buffer, spec.slot);
            let backing = std::slice::from_mut(&mut spec._buffer);
            let paired = buffer_bytes(
                backing,
                Slice {
                    buffer: 0,
                    ..scores
                },
                rows * 4,
            )
            .unwrap()
            .to_vec();
            for prepared in [false, true] {
                let handles = head.table(model);
                let base = model.handles.len();
                let command = Pending::begin(&model.queue).unwrap();
                {
                    let mut e =
                        unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles) }
                            .unwrap();
                    head.encode_vocab(
                        &mut e,
                        &model.bindings,
                        base,
                        0,
                        head.token_slot(base, 0, 0),
                        prepared,
                    )
                    .unwrap();
                }
                command.finish().unwrap();
                assert_eq!(&head.read_drafts(1).unwrap()[0], ids);
                let ordinary = MtpHead::at(model.bindings.vocab_prune.unwrap(), prune::PARTIAL);
                assert!(
                    buffer_bytes(&mut model.buffers, ordinary, rows * 4).unwrap() == paired,
                    "live row score bits changed in lane {s}, prepared solo {prepared}"
                );
            }
            println!("MTP_PREPARED_VOCAB bit_exact_scores lane={s} rows={rows}");
        }
        restore(head, &before);
    }

    #[test]
    #[ignore = "loads one real model and its head, requires exclusive GPU access on M5 Pro"]
    fn prepared_vocab_dispatch_preserves_row_order_drafts_and_state() {
        let f = File::open(env::var_os("LWIE_TEST_GGUF").unwrap()).unwrap();
        let length = f.metadata().unwrap().len();
        let mut model = NativeModel::load_sequences(BufReader::new(f), length, 256, 2).unwrap();
        let mut head = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap()).unwrap();
        assert!(model.pipelines.mtp_vocab_identity().is_none());
        assert!(
            !head.prepare_vocab_scoring(&mut model),
            "no configured speculation or shortlist"
        );
        model.enable_speculation().unwrap();
        assert!(
            !head.prepare_vocab_scoring(&mut model),
            "default exact head stays original"
        );

        let mode = DraftVocab::Context(PREPARED_VOCAB_PREFIX);
        head.set_variants(&[mode]).unwrap();
        let memory = model.metal_allocated_bytes();
        let start = Instant::now();
        assert!(head.prepare_vocab_scoring(&mut model));
        let initial_us = start.elapsed().as_secs_f64() * 1e6;
        let identity = head.prepared_vocab.clone().unwrap();
        let start = Instant::now();
        assert!(head.prepare_vocab_scoring(&mut model));
        println!("MTP_PREPARED_VOCAB init_us={initial_us:.3} reuse_us={:.3} metal_before={} metal_after={}",
            start.elapsed().as_secs_f64() * 1e6, memory, model.metal_allocated_bytes());
        assert!(std::rc::Rc::ptr_eq(
            &identity,
            head.prepared_vocab.as_ref().unwrap()
        ));
        assert_eq!([0, 1].map(|s| model.position_of(s)), [Some(0); 2]);
        assert_eq!(memory, model.metal_allocated_bytes());

        let lanes = [0, 1].map(|s| {
            model.select(s).unwrap();
            head.select(s).unwrap();
            let start = 50_000 + s as u32 * 127;
            let ids: Vec<_> = (start..start + 30 + s as u32).collect();
            let anchor =
                prefill_with_head_as(&mut model, &mut head, &ids, PrefillHead::Empty).unwrap();
            head.start_vocab(&mut model, &[]).unwrap();
            assert!(head.prepared_subset(&head.subset));
            assert_eq!(head.subset.ids.len(), PREPARED_VOCAB_PREFIX as usize);
            DraftLane {
                sequence: s,
                position: model.position(),
                anchor,
                length: 1,
            }
        });
        compare(&model, &mut head, lanes, [1, 0]); // No private suffix in either lane.

        let private = [[77_777, 88_888, 99_999], [60_100, 60_101, 60_102]];
        for (s, ids) in private.iter().enumerate() {
            head.select(s).unwrap();
            head.observe_vocab(&mut model, &ids[..1 + s]).unwrap();
            assert!(head
                .subset
                .ids
                .iter()
                .take(PREPARED_VOCAB_PREFIX as usize)
                .copied()
                .eq(0..PREPARED_VOCAB_PREFIX));
        }
        check_score_bits(&mut model, &mut head, lanes);
        let skew = [
            DraftLane {
                length: 3,
                ..lanes[0]
            },
            lanes[1],
        ];
        compare(&model, &mut head, skew, [1, 2]); // Both private tails, one odd.
        let parked = [
            skew[0],
            DraftLane {
                length: 0,
                ..lanes[1]
            },
        ];
        compare(&model, &mut head, parked, [0, 3]);

        head.select(1).unwrap();
        head.subset.full = true;
        compare(&model, &mut head, skew, [0, 0]);
        head.select(1).unwrap();
        head.subset.full = false;
        head.set_variants(&[DraftVocab::Context(4)]).unwrap();
        compare(&model, &mut head, skew, [0, 0]);
        head.set_variants(&[mode]).unwrap();
        head.select(1).unwrap();
        head.reset(lanes[1].position).unwrap();
        assert!(!head.prepared_subset(&head.subset));
        compare(&model, &mut head, skew, [0, 0]);
        head.select(1).unwrap();
        head.start_vocab(&mut model, &private[1]).unwrap();
        compare(&model, &mut head, skew, [1, 2]);

        // A shortlist gathered from another model must not certify a new
        // trunk prefix. A different head on the prepared model also starts
        // without opt-in even when the PSOs remain cached.
        head.select(1).unwrap();
        head.subset.canonical_vocab = Some(std::rc::Rc::new(()));
        compare(&model, &mut head, skew, [0, 0]);
        head.prepared_vocab = None;
        assert!(!head.uses_prepared_vocab(&model));
        assert!(model.pipelines.mtp_vocab_identity().is_some());
        assert!(
            !head.prepare_vocab_scoring(&mut model),
            "no first request setup"
        );
        assert_eq!(memory, model.metal_allocated_bytes());

        // Cover the public caller across short, unequal requests and a lane
        // ending before its peer, without changing the verifier or policy.
        let prompts = [
            &[195, 1102, 11296, 404, 844, 295][..],
            &[785, 1399, 315, 279, 1817][..],
        ];
        let limits = [17, 11];
        let mut run = |head: &mut MtpHead| {
            crate::native_model::sequences::generate_speculative(
                &mut model,
                &prompts,
                &limits,
                u32::MAX,
                Some(head),
            )
            .unwrap()
        };
        let original = run(&mut head);
        head.prepared_vocab = Some(identity);
        let prepared = run(&mut head);
        assert!(original.drafted.iter().all(|&n| n > 0));
        assert_eq!(original.drafted, prepared.drafted);
        assert_eq!(original.head, prepared.head);
        assert_eq!(original.rows, prepared.rows);
        for (s, limit) in limits.into_iter().enumerate() {
            assert_eq!(original.joint.sequences[s].output.len(), limit);
            assert_eq!(
                original.joint.sequences[s].output,
                prepared.joint.sequences[s].output
            );
        }
    }
}

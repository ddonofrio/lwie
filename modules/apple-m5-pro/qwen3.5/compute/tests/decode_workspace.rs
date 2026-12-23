use lwie::{
    attention_inputs::KV_SLOT_BYTES,
    decode_workspace::{DecodeWorkspace, Persistent},
};

#[test]
fn layers_keep_private_state_but_reuse_mixer_scratch() {
    let capacity = 128;
    let cap = 3 * 1024 * 1024;
    let plan = DecodeWorkspace::new(capacity, cap).unwrap();
    let mut ranges = vec![plan.rotation()];
    let mut recurrent = 0;
    let mut attention = 0;
    for (layer, storage) in plan.persistent().iter().enumerate() {
        match *storage {
            Persistent::Recurrent { history, state } => {
                assert_ne!(layer % 4, 3);
                assert_eq!(history.byte_len, 3 * 8192 * 4);
                assert_eq!(state.byte_len, 32 * 128 * 128 * 4);
                ranges.extend([history, state]);
                recurrent += 1;
            }
            Persistent::Attention { key, value } => {
                assert_eq!(layer % 4, 3);
                assert_eq!(key.byte_len, capacity * KV_SLOT_BYTES);
                assert_eq!(value.byte_len, key.byte_len);
                ranges.extend([key, value]);
                attention += 1;
            }
        }
    }
    #[cfg(feature = "attention-chunked")]
    {
        let partials = plan.partials();
        assert_eq!(
            Some(partials.byte_len),
            lwie::attention_dispatch::attention_partials_bytes(
                capacity,
                lwie::decode_workspace::PARTIAL_ROWS
            )
        );
        assert_eq!(plan.attention(3).unwrap().partials, partials.start);
        assert_eq!(plan.attention(31).unwrap().partials, partials.start);
        ranges.push(partials);
    }
    assert_eq!(
        (recurrent, attention, plan.reset_ranges().count()),
        (24, 8, 48)
    );
    assert!(plan.buffer_lengths().iter().all(|length| *length <= cap));
    ranges.sort_by_key(|r| (r.start.buffer, r.start.byte_offset));
    for r in &ranges {
        assert_eq!(r.start.byte_offset % 256, 0);
        assert!(r.start.byte_offset + r.byte_len <= plan.buffer_lengths()[r.start.buffer]);
    }
    for pair in ranges.windows(2) {
        if pair[0].start.buffer == pair[1].start.buffer {
            assert!(pair[0].start.byte_offset + pair[0].byte_len <= pair[1].start.byte_offset);
        }
    }

    let recurrent = plan.recurrent(0).unwrap();
    let attention = plan.attention(3).unwrap();
    assert_eq!(recurrent.qkv, attention.query_gate);
    assert_eq!(recurrent.mixed, attention.mixed);
    assert_eq!(recurrent.output, attention.output);
    assert_ne!(recurrent.qkv, recurrent.mixed);
    assert_ne!(recurrent.mixed, recurrent.output);
    assert_ne!(recurrent.history, plan.recurrent(1).unwrap().history);
    assert!(plan.attention(0).is_none());
    assert!(plan.recurrent(3).is_none());
    assert!(plan.recurrent(32).is_none());
}

#[test]
fn reject_zero_capacity_and_unrepresentable_cache_or_state() {
    assert!(DecodeWorkspace::new(0, usize::MAX).is_err());
    assert!(DecodeWorkspace::new(usize::MAX, usize::MAX).is_err());
    let limit = 2 * 1024 * 1024;
    assert!(DecodeWorkspace::new(8, limit - 1).is_err());
    assert!(DecodeWorkspace::new(limit / KV_SLOT_BYTES + 1, limit).is_err());
    let largest = limit / KV_SLOT_BYTES;
    // With eight rows the chunk partials outgrow an FP16 cache, so they also
    // decide whether the largest cache that fits the limit is accepted.
    #[cfg(feature = "attention-chunked")]
    let fits = lwie::attention_dispatch::attention_partials_bytes(
        largest,
        lwie::decode_workspace::PARTIAL_ROWS,
    )
    .is_some_and(|bytes| bytes <= limit);
    #[cfg(not(feature = "attention-chunked"))]
    let fits = true;
    assert_eq!(DecodeWorkspace::new(largest, limit).is_ok(), fits);
    assert!(DecodeWorkspace::new(largest / 2, limit).is_ok());
}

/// Every range of one sequence: its recurrent states, rings and K/V caches.
fn ranges_of(plan: &DecodeWorkspace, s: usize) -> Vec<lwie::decode_workspace::Range> {
    plan.persistent_of(s)
        .unwrap()
        .iter()
        .flat_map(|p| match *p {
            Persistent::Recurrent { history, state } => [history, state],
            Persistent::Attention { key, value } => [key, value],
        })
        .collect()
}

#[test]
fn one_sequence_is_the_single_sequence_layout_byte_for_byte() {
    for (capacity, cap) in [
        (128, 3 * 1024 * 1024),
        (3099, 256 * 1024 * 1024),
        (51_200, 1 << 30),
    ] {
        let single = DecodeWorkspace::new(capacity, cap).unwrap();
        let one = DecodeWorkspace::with_sequences(capacity, cap, 1).unwrap();
        assert_eq!(single.buffer_lengths(), one.buffer_lengths());
        assert_eq!(single.persistent(), one.persistent());
        assert_eq!(one.sequences(), 1);
        assert_eq!(one.persistent_of(0).unwrap(), one.persistent());
        assert!(one.persistent_of(1).is_none());
    }
    assert!(DecodeWorkspace::with_sequences(128, 3 * 1024 * 1024, 0).is_err());
}

#[test]
fn each_sequence_owns_its_states_rings_and_caches_and_shares_the_scratch() {
    for (capacity, cap) in [
        (128, 3 * 1024 * 1024),
        (3099, 256 * 1024 * 1024),
        (51_200, 1 << 30),
    ] {
        let mut plan = DecodeWorkspace::with_sequences(capacity, cap, 2).unwrap();
        assert_eq!(plan.sequences(), 2);
        let single = DecodeWorkspace::new(capacity, cap).unwrap();
        // Shared scratch sits where the single-sequence layout puts it.
        assert_eq!(plan.hidden(), single.hidden());
        assert_eq!(plan.rotation(), single.rotation());
        // Sizes per sequence are the single sequence's.
        for s in 0..2 {
            for (a, b) in plan
                .persistent_of(s)
                .unwrap()
                .iter()
                .zip(single.persistent())
            {
                match (*a, *b) {
                    (
                        Persistent::Recurrent { history, state },
                        Persistent::Recurrent {
                            history: h,
                            state: t,
                        },
                    ) => assert_eq!((history.byte_len, state.byte_len), (h.byte_len, t.byte_len)),
                    (
                        Persistent::Attention { key, value },
                        Persistent::Attention { key: k, value: v },
                    ) => assert_eq!((key.byte_len, value.byte_len), (k.byte_len, v.byte_len)),
                    _ => panic!("layer kinds differ"),
                }
            }
        }
        // No range of either sequence overlaps another range or straddles a buffer.
        let mut all: Vec<_> = (0..2).flat_map(|s| ranges_of(&plan, s)).collect();
        all.extend([plan.rotation(), plan.hidden()]);
        all.sort_by_key(|r| (r.start.buffer, r.start.byte_offset));
        for r in &all {
            assert_eq!(r.start.byte_offset % 256, 0);
            assert!(r.start.byte_offset + r.byte_len <= plan.buffer_lengths()[r.start.buffer]);
        }
        for pair in all.windows(2) {
            if pair[0].start.buffer == pair[1].start.buffer {
                assert!(pair[0].start.byte_offset + pair[0].byte_len <= pair[1].start.byte_offset);
            }
        }
        assert!(plan.buffer_lengths().iter().all(|&len| len <= cap));
        // The selected sequence is what every single-sequence accessor sees.
        assert_eq!(plan.selected(), 0);
        let first = *plan.persistent();
        let resets_0: Vec<_> = plan.reset_ranges().collect();
        assert_eq!(
            resets_0,
            plan.reset_ranges_of(0).unwrap().collect::<Vec<_>>()
        );
        plan.select(1).unwrap();
        assert_eq!(plan.selected(), 1);
        assert_eq!(plan.persistent(), plan.persistent_of(1).unwrap());
        assert_ne!(plan.persistent(), &first);
        let resets_1: Vec<_> = plan.reset_ranges().collect();
        assert_eq!(resets_1.len(), 48);
        let own = ranges_of(&plan, 1);
        assert!(resets_1.iter().all(|r| own.contains(r)));
        assert!(resets_1.iter().all(|r| !resets_0.contains(r)));
        let (Some(a), Some(r)) = (plan.attention(3), plan.recurrent(0)) else {
            panic!("layer kinds")
        };
        let Persistent::Attention { key, value } = plan.persistent_of(1).unwrap()[3] else {
            panic!("layer 3")
        };
        let Persistent::Recurrent { history, state } = plan.persistent_of(1).unwrap()[0] else {
            panic!("layer 0")
        };
        assert_eq!(
            (a.key_cache, a.value_cache, r.history, r.state),
            (key.start, value.start, history.start, state.start)
        );
        let Persistent::Attention { key: key_0, .. } = first[3] else {
            panic!("layer 3")
        };
        assert_eq!(plan.attention_of(3, 0).unwrap().key_cache, key_0.start);
        // Scratch slices are the same whichever sequence is selected.
        let (a0, r0) = (
            plan.attention_of(3, 0).unwrap(),
            plan.recurrent_of(0, 0).unwrap(),
        );
        assert_eq!(
            (a.query_gate, a.mixed, r.qkv, r.mixed),
            (a0.query_gate, a0.mixed, r0.qkv, r0.mixed)
        );
        assert!(plan.select(2).is_err());
        assert_eq!(plan.selected(), 1);
    }
}

#[test]
fn two_sequences_at_the_test_capacity_split_across_buffers_without_straddling() {
    // A toy device limit forces the arena to open new buffers.
    let cap = 256 * 1024 * 1024;
    let plan = DecodeWorkspace::with_sequences(51_200, cap, 2).unwrap();
    assert!(plan.buffer_lengths().len() > 2);
    for s in 0..2 {
        for r in ranges_of(&plan, s) {
            assert!(r.start.byte_offset + r.byte_len <= plan.buffer_lengths()[r.start.buffer]);
        }
    }
    let kv: usize = (0..2)
        .flat_map(|s| ranges_of(&plan, s))
        .filter(|r| r.byte_len == 51_200 * KV_SLOT_BYTES)
        .map(|r| r.byte_len)
        .sum();
    assert_eq!(kv, 2 * 8 * 2 * 51_200 * KV_SLOT_BYTES);
}

/// A 50,000-token prompt plus 1,024 generated tokens, with slack: the K/V of
/// the eight attention layers, the rotation rows and the chunk partials are
/// the parts that grow with the capacity; each range stays inside one buffer
/// even when the device limit makes the arena split them across buffers.
#[test]
fn a_long_context_workspace_lays_out_every_cache_in_whole_ranges() {
    let capacity = 51_200;
    let limit = 256 * 1024 * 1024;
    let plan = DecodeWorkspace::new(capacity, limit).unwrap();
    let kv: usize = plan
        .persistent()
        .iter()
        .map(|p| match *p {
            Persistent::Attention { key, value } => {
                assert_eq!(key.byte_len, capacity * KV_SLOT_BYTES);
                assert!(
                    key.start.byte_offset + key.byte_len <= plan.buffer_lengths()[key.start.buffer]
                );
                assert!(
                    value.start.byte_offset + value.byte_len
                        <= plan.buffer_lengths()[value.start.buffer]
                );
                key.byte_len + value.byte_len
            }
            Persistent::Recurrent { .. } => 0,
        })
        .sum();
    assert_eq!(kv, 8 * 2 * capacity * KV_SLOT_BYTES);
    #[cfg(feature = "kv-fp16")]
    assert_eq!(kv, 1_677_721_600);
    assert_eq!(plan.rotation().byte_len, capacity * 32 * 2 * 4);
    #[cfg(feature = "attention-chunked")]
    assert_eq!(
        plan.partials().byte_len,
        800 * 16 * 260 * 4 * lwie::decode_workspace::PARTIAL_ROWS
    );
    assert!(plan.buffer_lengths().len() > 1 && plan.buffer_lengths().iter().all(|&l| l <= limit));
}

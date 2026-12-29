use lwie::attention_inputs::{prepare_head, text_rotation, KvSlot, HEAD, ROTARY_PAIRS};

#[test]
fn text_rotation_pairs_halves_and_leaves_tail_normalized() {
    let mut head = [0.; HEAD];
    head[0] = 2.;
    head[32] = 3.;
    head[64] = 4.;
    let mut weights = [1.; HEAD];
    weights[32] = 2.;
    let mut rotation = [[1., 0.]; ROTARY_PAIRS];
    rotation[0] = [0., 1.]; // exact quarter turn at channel pair 0/32
    prepare_head(&mut head, &weights, &rotation, 1e-6);
    let scale = (29.0_f32 / 256.0 + 1e-6).sqrt().recip();
    for (index, expected) in [(0, -6. * scale), (32, 2. * scale), (64, 4. * scale)] {
        assert!((head[index] - expected).abs() < 1e-6);
    }
    assert!(head
        .iter()
        .enumerate()
        .all(|(i, v)| [0, 32, 64].contains(&i) || *v == 0.));
}

#[test]
fn rotation_rows_follow_absolute_text_positions() {
    assert_eq!(text_rotation(0), [[1., 0.]; ROTARY_PAIRS]);
    for (position, pair, phase) in [
        (1, 0, 1.0_f64),
        (2, 0, 2.0),
        (4096, 16, 4096.0 / 10_f64.powf(3.5)),
    ] {
        let [cos, sin] = text_rotation(position)[pair];
        assert!((f64::from(cos) - phase.cos()).abs() < 3e-7);
        assert!((f64::from(sin) - phase.sin()).abs() < 3e-7);
    }
}

#[test]
fn second_slot_does_not_alias_first_and_prefix_excludes_future_slots() {
    let first = KvSlot::new(0, 3).unwrap();
    let second = KvSlot::new(1, 3).unwrap();
    assert_eq!((first.byte_offset, first.prefix_tokens), (0, 1));
    assert_eq!(
        (second.byte_offset, second.prefix_tokens),
        (lwie::attention_inputs::KV_SLOT_BYTES, 2)
    );
    assert!(KvSlot::new(3, 3).is_none());
    assert!(KvSlot::new(0, 0).is_none());
    assert!(KvSlot::new(usize::MAX, usize::MAX).is_none());
}

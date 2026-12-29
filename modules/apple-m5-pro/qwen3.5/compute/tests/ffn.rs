use lwie::{
    decode_workspace::DecodeWorkspace,
    ffn::reference_row,
    q8::{Q8Row, Q8_BYTES},
};

fn packed(code: i8, half_scale: u16) -> [u8; Q8_BYTES] {
    let mut row = [code as u8; Q8_BYTES];
    row[..2].copy_from_slice(&half_scale.to_le_bytes());
    row
}

#[test]
fn signed_gate_uses_silu_before_multiplying_the_up_projection() {
    let half = 0x3800;
    let input = [0.125_f32; 32];
    let up_bytes = packed(-3, half);
    let up = Q8Row::new(&up_bytes, 32).unwrap();
    for code in [-2, 0, 2] {
        let gate_bytes = packed(code, half);
        let gate = Q8Row::new(&gate_bytes, 32).unwrap();
        let g = 2.0 * code as f32;
        let expected = g / (1.0 + (-g).exp()) * -6.0;
        assert!((reference_row(&gate, &up, &input).unwrap() - expected).abs() < 1e-5);
    }
}

#[test]
fn ffn_reuses_mixer_storage_but_does_not_alias_its_live_input_or_output() {
    let plan = DecodeWorkspace::new(8, 2 * 1024 * 1024).unwrap();
    let ffn = plan.ffn();
    let mixer = plan.recurrent(0).unwrap();
    assert_eq!(ffn.activated, mixer.mixed);
    assert_eq!(ffn.normalized, mixer.input);
    assert_eq!(ffn.projected, mixer.output);
    assert_ne!(ffn.activated, ffn.projected);
    assert!(ffn.activated.byte_offset + 12288 * 4 <= plan.buffer_lengths()[ffn.activated.buffer]);
}

use lwie::delta_output::gate_delta_output;

#[test]
fn heads_normalize_independently_and_reuse_channel_weights() {
    let mut output = [3., 4., 0., -2.];
    let log_three = 3_f32.ln();
    // SiLU(+ln(3)) = 3 ln(3)/4 and SiLU(-ln(3)) = -ln(3)/4.
    let z = [log_three, -log_three, 0., log_three];
    gate_delta_output(&mut output, &z, &[2., -1.], 0.5).unwrap();
    let expected = [
        6. * (0.75 * log_three) / 13_f32.sqrt(),
        log_three / 13_f32.sqrt(),
        0.,
        2. * (0.75 * log_three) / 2.5_f32.sqrt(),
    ];
    for (&actual, expected) in output.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn zero_output_stays_zero_under_extreme_gates() {
    let mut output = [0.; 4];
    gate_delta_output(&mut output, &[-1000., 1000., 0., 1.], &[1., -2.], 1e-6).unwrap();
    assert_eq!(output, [0.; 4]);
}

#[test]
fn invalid_shape_or_epsilon_preserves_output() {
    let mut output = [1., 2., 3., 4.];
    assert!(gate_delta_output(&mut output, &[1.; 3], &[1.; 2], 1e-6).is_err());
    assert!(gate_delta_output(&mut output, &[1.; 4], &[1.; 3], 1e-6).is_err());
    assert!(gate_delta_output(&mut output, &[1.; 4], &[], 1e-6).is_err());
    for eps in [0., f32::NAN, f32::INFINITY] {
        assert!(gate_delta_output(&mut output, &[1.; 4], &[1.; 2], eps).is_err());
    }
    assert_eq!(output, [1., 2., 3., 4.]);
}

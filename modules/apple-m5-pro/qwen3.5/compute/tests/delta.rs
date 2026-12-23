use lwie::delta::delta_step;

fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

#[test]
fn decay_precedes_prediction_and_output_reads_the_updated_state() {
    let mut state = [1., 2., 3., 4.];
    let mut out = [0.; 2];
    let (q, k, v) = ([2., -1.], [1., 0.], [5., 7.]);
    delta_step(&mut state, &q, &k, &v, 0.5_f32.ln(), 0.5, &mut out).unwrap();
    assert_eq!(state, [2.75, 1., 4.25, 2.]);
    close(out[0], 4.5 / 2_f32.sqrt());
    close(out[1], 6.5 / 2_f32.sqrt());
    // An update with beta zero reads the state left by the preceding token.
    delta_step(&mut state, &q, &k, &[0.; 2], 0., 0., &mut out).unwrap();
    assert_eq!(state, [2.75, 1., 4.25, 2.]);
    close(out[0], 4.5 / 2_f32.sqrt());
    close(out[1], 6.5 / 2_f32.sqrt());
}

#[test]
fn zero_state_is_updated_by_an_outer_product() {
    let mut state = [0.; 4];
    let mut out = [0.; 2];
    delta_step(
        &mut state,
        &[0., 1.],
        &[2., -1.],
        &[1., -2.],
        0.,
        1.,
        &mut out,
    )
    .unwrap();
    assert_eq!(state, [2., -1., -4., 2.]);
    close(out[0], -1. / 2_f32.sqrt());
    close(out[1], 2. / 2_f32.sqrt());
}

#[test]
fn malformed_inputs_are_rejected_before_mutating_state() {
    let mut state = [1.; 4];
    let mut out = [2.; 2];
    for (q, gate, beta) in [
        (&[0.][..], 0., 0.),
        (&[0.; 2][..], f32::NAN, 1.),
        (&[0.; 2][..], 1., 1.),
        (&[0.; 2][..], 0., 1.5),
    ] {
        assert!(delta_step(&mut state, q, &[0.; 2], &[0.; 2], gate, beta, &mut out).is_err());
    }
    assert!(delta_step(
        &mut state[..3],
        &[0.; 2],
        &[0.; 2],
        &[0.; 2],
        0.,
        0.,
        &mut out
    )
    .is_err());
    assert_eq!(state, [1.; 4]);
    assert_eq!(out, [2.; 2]);
}

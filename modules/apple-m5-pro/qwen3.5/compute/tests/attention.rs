use lwie::attention::attention_head;

#[test]
fn gates_weighted_values_over_the_visible_prefix() {
    // At width one, a log-score difference of ln(3) gives weights 1:3.
    let mut out = [0.];
    attention_head(&[1.], &[0.], &[0., 3_f32.ln()], &[2., 6.], &mut out).unwrap();
    assert!((out[0] - 2.5).abs() < 1e-6);
}

#[test]
fn normalizes_large_scores_without_overflow() {
    let mut out = [0., 0.];
    attention_head(
        &[1000., 1000.],
        &[0., 0.],
        &[2., 2., 2., 2.],
        &[2., 6., 6., 2.],
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [2., 2.]);
}

#[test]
fn rejects_partial_or_empty_caches_before_writing() {
    let mut out = [9., 9.];
    for (keys, values) in [
        (&[][..], &[][..]),
        (&[0.; 3][..], &[0.; 3][..]),
        (&[0.; 2][..], &[0.; 4][..]),
    ] {
        assert!(attention_head(&[0.; 2], &[0.; 2], keys, values, &mut out).is_err());
    }
    assert!(attention_head(&[0.; 2], &[0.], &[0.; 2], &[0.; 2], &mut out).is_err());
    assert_eq!(out, [9., 9.]);
}

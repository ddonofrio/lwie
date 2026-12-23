use lwie::residual_rms::reference;

#[test]
fn residual_is_added_before_weighted_normalization_and_persisted() {
    let mut hidden = vec![1.0; 4096];
    let mut residual = vec![-1.0; 4096];
    let mut weights = vec![1.0; 4096];
    let mut normalized = vec![f32::NAN; 4096];
    residual[4095] = 63.0;
    weights[4095] = 0.5;
    reference(
        &mut hidden,
        Some(&residual),
        &weights,
        &mut normalized,
        1e-6,
    )
    .unwrap();
    // Exactly one nonzero lane contributes 64 squared / 4096 = 1 to RMS.
    assert!(hidden[..4095].iter().all(|&x| x == 0.0));
    assert!(normalized[..4095].iter().all(|&x| x == 0.0));
    assert_eq!(hidden[4095], 64.0);
    assert!((normalized[4095] - 32.0).abs() < 1e-4);
}

#[test]
fn plain_mode_leaves_hidden_unchanged_and_rejects_bad_inputs() {
    let mut hidden = vec![-2.0; 4096];
    let weights = vec![2.0; 4096];
    let mut normalized = vec![0.0; 4096];
    reference(&mut hidden, None, &weights, &mut normalized, 1e-6).unwrap();
    assert!(hidden.iter().all(|&x| x == -2.0));
    assert!(normalized.iter().all(|&x| (x + 2.0).abs() < 1e-5));
    assert!(reference(&mut hidden, Some(&[]), &weights, &mut normalized, 1e-6).is_err());
    assert!(reference(&mut hidden, None, &weights, &mut normalized, f32::NAN).is_err());
}

use lwie::output::reference_greedy;

#[test]
fn greedily_selects_smallest_id_on_ties_and_skips_nan() {
    assert_eq!(reference_greedy(&[f32::NAN; 2]), None);
    assert_eq!(reference_greedy(&[f32::NAN, f32::NEG_INFINITY]), Some(1));
    assert_eq!(reference_greedy(&[0.0, -0.0]), Some(0));
    let mut scores = vec![0.0; 248_320];
    scores[511] = 9.0;
    scores[512] = 9.0;
    scores[1024] = f32::NAN;
    assert_eq!(reference_greedy(&scores), Some(511));
    scores[248_319] = f32::INFINITY;
    assert_eq!(reference_greedy(&scores), Some(248_319));
}

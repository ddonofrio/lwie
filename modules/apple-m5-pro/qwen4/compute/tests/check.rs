use lwie_qwen4_metal::check::{difference, Report};

#[test]
fn errors_are_over_the_size_of_the_expected_values() {
    let found = difference(&[3.0, -4.0, 0.0, 0.0], &[3.0, -4.0, 0.0, 1.0]);
    assert!(
        (found.mean - 0.2).abs() < 1e-12 && (found.largest - 0.4).abs() < 1e-12,
        "{found:?}"
    );
}

fn passes(limit: f64, expected: &[f32], found: &[f32]) -> bool {
    let mut report = Report::default();
    report.compare("output", limit, expected, found);
    report.passed()
}

#[test]
fn a_kernel_that_returns_zeros_fails() {
    let expected = [0.5, -1.0, 2.0];
    assert!(passes(1e-5, &expected, &expected));
    assert!(!passes(1e-5, &expected, &[0.0; 3]));
    // The largest value of a row can hide among small errors in the mean.
    assert!(!passes(
        5e-3,
        &[1.0; 10_000],
        &std::array::from_fn::<_, 10_000, _>(|i| if i == 7 { 1.01 } else { 1.0 })
    ));
}

#[test]
fn rounded_rows_have_a_limit_of_the_mean() {
    let passes = |error: f32, others: f32| {
        let mut report = Report::default();
        let found: [f32; 10_000] =
            std::array::from_fn(|i| 1.0 + if i == 7 { error } else { others });
        report.compare_rounded("output", 5e-3, &[1.0; 10_000], &found);
        report.passed()
    };
    assert!(passes(0.04, 1e-3));
    assert!(!passes(0.06, 1e-3));
    assert!(!passes(0.0, 6e-3));
}

#[test]
fn each_token_has_ten_times_the_limit_of_all() {
    let passes = |change: fn(usize) -> f32| {
        let mut report = Report::default();
        let expected: [f32; 10_000] =
            std::array::from_fn(|i| if i / 100 % 2 == 0 { 1.0 } else { -1.0 });
        let found: [f32; 10_000] = std::array::from_fn(|i| expected[i] + change(i));
        report.compare_tokens("output", 3e-2, 100, &expected, &found);
        report.passed()
    };
    // A single value of a token, a token, and all of them.
    assert!(passes(|i| if i == 7 { 0.5 } else { 0.0 }));
    assert!(passes(|i| if i < 100 { 0.29 } else { 0.0 }));
    assert!(!passes(|i| if i < 100 { 0.31 } else { 0.0 }));
    assert!(!passes(|_| 0.031));
    // One value by more than the size of its row, in a row that stays within its limit.
    assert!(passes(|i| if i == 7 { 0.99 } else { 0.0 }));
    assert!(!passes(|i| if i == 7 { 1.01 } else { 0.0 }));
    assert!(!passes(|i| if i == 7 { f32::NAN } else { 0.0 }));
}

#[test]
fn an_error_has_the_bound_of_its_value() {
    let passes = |found: &[f32], bounds: &[f32]| {
        let mut report = Report::default();
        report.compare_bounded("output", 5e-1, &[1.0, 20.0], found, bounds);
        report.passed()
    };
    assert!(passes(&[1.0, 21.0], &[0.01, 1.5]));
    assert!(!passes(&[1.1, 20.0], &[0.01, 1.5]));
    assert!(!passes(&[1.0, 21.0], &[0.01, 0.5]));
    assert!(passes(&[1.0, 20.0], &[0.0, 0.0]));
    assert!(!passes(&[1.0, f32::NAN], &[0.01, 1.5]));
    assert!(!passes(&[1.0, 20.0], &[0.01]));
}

#[test]
fn a_limit_of_zero_asks_for_equal_values() {
    assert!(passes(0.0, &[1.0, 0.0], &[1.0, -0.0]));
    assert!(!passes(0.0, &[1.0], &[1.0 + f32::EPSILON]));
}

#[test]
fn what_cannot_be_compared_fails() {
    let limit = f64::MAX;
    assert!(!passes(limit, &[1.0, 2.0], &[1.0]));
    assert!(!passes(limit, &[1.0], &[f32::NAN]));
    assert!(!passes(limit, &[f32::INFINITY], &[f32::INFINITY]));
    assert!(!passes(limit, &[0.0], &[1e-9]));
    assert!(!passes(limit, &[], &[]));
    assert!(passes(limit, &[0.0], &[0.0]));
    assert!(!Report::default().passed());
}

#[test]
fn one_output_over_its_limit_fails_the_report() {
    let mut report = Report::default();
    report.compare("good", 1e-5, &[1.0], &[1.0]);
    report.compare("bad", 1e-5, &[1.0], &[2.0]);
    assert!(!report.passed());
    let text = report.to_string();
    let failed: Vec<_> = text
        .lines()
        .filter(|line| line.contains("FAILED"))
        .collect();
    assert_eq!(failed.len(), 1);
    assert!(failed[0].starts_with("bad"));
}

#[test]
fn equal_bits_tell_the_zeros_apart() {
    let passes = |expected: &[f32], found: &[f32]| {
        let mut report = Report::default();
        report.equal_bits("output", expected, found);
        report.passed()
    };
    assert!(passes(&[1.0, -0.0], &[1.0, -0.0]));
    assert!(!passes(&[1.0, 0.0], &[1.0, -0.0]));
    assert!(!passes(&[1.0], &[1.0 + f32::EPSILON]));
    assert!(!passes(&[1.0], &[]));
    assert!(!passes(&[], &[]));
}

#[test]
fn the_best_values_agree_apart_from_ties() {
    // Errors of 0.01 on both sides, so values within about 0.085 are ties.
    let expected: Vec<f32> = (0..1000).map(|at| at as f32 / 10.0).collect();
    let mut found: Vec<f32> = expected
        .iter()
        .enumerate()
        .map(|(at, value)| value + if at % 2 == 0 { 0.01 } else { -0.01 })
        .collect();
    let share = |expected: &[f32], found: &[f32]| {
        lwie_qwen4_metal::check::best_share(1000, 20, expected, found)
    };
    assert_eq!(share(&expected, &found), 0.0);
    // One wrong score enters the best ones. The mean of a wide row hides it.
    found[500] = 99.0;
    assert!(share(&expected, &found) > 1.0);
    // Two values that change places are a tie.
    let mut near = expected.clone();
    near[979] = near[980] - 0.001;
    let mut found: Vec<f32> = near
        .iter()
        .enumerate()
        .map(|(at, value)| value + if at % 2 == 0 { -0.01 } else { 0.01 })
        .collect();
    let tie = share(&near, &found);
    assert!(tie > 0.0 && tie < 1.0, "{tie}");
    found[3] = f32::NAN;
    assert_eq!(share(&near, &found), f64::INFINITY);
}

use lwie::conv::convolve_silu;

fn expected(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
fn second_token_reads_the_first_raw_projection_not_its_activation() {
    let weights = [0., 0., 2., 3., 0., 0., 0.5, 1.];
    let mut history = [0.; 6];
    let mut first = [1., -2.];
    convolve_silu(&mut first, &mut history, &weights, 0).unwrap();
    assert_eq!(first, [expected(3.), expected(-2.)]);
    assert_eq!(history, [1., -2., 0., 0., 0., 0.]);

    let mut second = [2., 3.];
    convolve_silu(&mut second, &mut history, &weights, 1).unwrap();
    assert_eq!(second, [expected(8.), expected(2.)]);
    assert_eq!(history, [1., -2., 2., 3., 0., 0.]);
}

#[test]
fn the_fourth_token_reads_the_oldest_slot_before_overwriting_it() {
    let mut history = [1., 2., 3.];
    let mut qkv = [4.];
    convolve_silu(&mut qkv, &mut history, &[1., 10., 100., 1000.], 0).unwrap();
    assert_eq!(qkv, [expected(4321.)]);
    assert_eq!(history, [4., 2., 3.]);
}

#[test]
fn invalid_slot_and_partial_buffers_make_no_changes() {
    let mut history = [1.; 3];
    let mut qkv = [2.];
    assert!(convolve_silu(&mut qkv, &mut history, &[1.; 4], 3).is_err());
    assert!(convolve_silu(&mut qkv, &mut history[..2], &[1.; 4], 0).is_err());
    assert!(convolve_silu(&mut qkv, &mut history, &[1.; 3], 0).is_err());
    assert_eq!(history, [1.; 3]);
    assert_eq!(qkv, [2.]);
}

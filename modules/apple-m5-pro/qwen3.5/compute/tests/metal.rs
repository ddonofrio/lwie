use lwie::metal::{Q8Dispatch, Q8_MATVEC_ENTRY};

#[test]
fn the_dispatch_preserves_the_packed_stride_and_pads_a_partial_threadgroup() {
    let dispatch = Q8Dispatch::new(5, 64).unwrap();
    assert_eq!(dispatch.threadgroups, 2);
    assert_eq!(dispatch.threads_per_group, 128);
    assert_eq!(dispatch.weights_bytes, 5 * 68);
    assert_eq!(dispatch.input_bytes, 64 * 4);
    assert_eq!(dispatch.output_bytes, 5 * 4);
    let mut params = [0; 8];
    params[..4].copy_from_slice(&5_u32.to_le_bytes());
    params[4..].copy_from_slice(&2_u32.to_le_bytes());
    assert_eq!(dispatch.params_bytes(), params);
}

#[test]
fn the_launch_contract_covers_the_target_output_projection() {
    let dispatch = Q8Dispatch::new(248_320, 4_096).unwrap();
    assert_eq!(dispatch.threadgroups, 62_080);
    assert_eq!(dispatch.weights_bytes, 1_080_688_640);
    assert_eq!(Q8_MATVEC_ENTRY, "lwie_q8_matvec");
}

#[test]
fn invalid_dimensions_are_rejected_without_rounding_or_truncation() {
    for (rows, cols) in [(0, 32), (1, 0), (1, 33), (usize::MAX, 32), (1, usize::MAX)] {
        assert!(Q8Dispatch::new(rows, cols).is_err());
    }
}

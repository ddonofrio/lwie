use lwie::{
    gguf::{Tensor, TensorType},
    weights::WeightPlan,
};

fn tensor(name: &str, offset: u64, bytes: u64) -> Tensor {
    Tensor {
        name: name.into(),
        offset,
        bytes,
        kind: TensorType::Q8_0,
        dimensions: vec![32, 1],
    }
}

#[test]
fn keeps_tensor_blocks_unchanged_and_retains_absolute_source_offsets() {
    let a = tensor("a", 16_384, 34);
    let b = tensor("b", 32_768, 68);
    let c = tensor("c", 49_152, 34);
    let plan = WeightPlan::new([&a, &b, &c], 400).unwrap();
    assert_eq!(plan.buffer_lengths(), &[324, 34]);
    let b = plan.placement("b").unwrap();
    assert_eq!((b.buffer, b.offset, b.source, b.len), (0, 256, 32_768, 68));
    let c = plan.placement("c").unwrap();
    assert_eq!((c.buffer, c.offset), (1, 0));
    assert!(plan.placement("missing").is_none());
}

#[test]
fn the_device_limit_is_exact_and_a_tensor_cannot_cross_buffers() {
    let a = tensor("a", 0, 256);
    let b = tensor("b", 256, 34);
    assert_eq!(
        WeightPlan::new([&a, &b], 290).unwrap().buffer_lengths(),
        &[290]
    );
    assert_eq!(
        WeightPlan::new([&a, &b], 289).unwrap().buffer_lengths(),
        &[256, 34]
    );
    assert!(WeightPlan::new([&a], 255).is_err());
    assert!(WeightPlan::new([&a], 0).is_err());
}

#[test]
fn validates_names_and_ranges_and_handles_alignment_overflow() {
    let a = tensor("a", 0, 34);
    assert!(WeightPlan::new([&a, &a], 512).is_err());
    assert!(WeightPlan::new([&tensor("empty", 0, 0)], 512).is_err());
    assert!(WeightPlan::new([&tensor("overflow", u64::MAX - 3, 34)], 512).is_err());
    let giant = tensor("giant", 0, u64::MAX - 1);
    let plan = WeightPlan::new([&giant, &a], u64::MAX).unwrap();
    assert_eq!(plan.buffer_lengths(), &[u64::MAX - 1, 34]);
}

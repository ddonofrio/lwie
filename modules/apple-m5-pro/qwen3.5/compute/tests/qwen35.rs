use lwie::{
    gguf::{
        Directory, Tensor,
        TensorType::{F32, Q8_0},
    },
    qwen35::{bind, Mixer},
};

#[path = "fixtures/qwen35.rs"]
mod fixture;
use fixture::directory;

fn rejected(directory: &Directory, needle: &str) {
    match bind(directory) {
        Ok(_) => panic!("invalid layout was accepted"),
        Err(error) => assert!(error.to_string().contains(needle), "{error}"),
    }
}

#[test]
fn the_exact_schema_binds_independently_of_directory_order() {
    let mut dir = directory();
    assert_eq!(dir.tensors.len(), 427);
    dir.tensors.reverse();
    let layout = bind(&dir).unwrap();
    assert_eq!(layout.layers.len(), 32);
    for (i, layer) in layout.layers.iter().enumerate() {
        assert_eq!(matches!(&layer.mixer, Mixer::Attention { .. }), i % 4 == 3);
    }
}

#[test]
fn missing_and_unexpected_tensors_are_rejected() {
    let mut dir = directory();
    dir.tensors[0].name = "unexpected".into();
    rejected(&dir, "Missing tensor token_embd.weight");
    let mut dir = directory();
    dir.tensors.push(Tensor {
        name: "extra".into(),
        dimensions: vec![1],
        kind: F32,
        offset: 0,
        bytes: 0,
    });
    rejected(&dir, "Unexpected tensor extra");
}

#[test]
fn a_duplicate_or_a_wrong_shape_or_type_is_rejected() {
    let mut dir = directory();
    dir.tensors[1].name = dir.tensors[0].name.clone();
    rejected(&dir, "Duplicate tensor");
    let mut dir = directory();
    dir.tensors[0].dimensions = vec![248320, 4096];
    rejected(&dir, "token_embd.weight");
    let mut dir = directory();
    dir.tensors[2].kind = Q8_0;
    rejected(&dir, "output_norm.weight");
}

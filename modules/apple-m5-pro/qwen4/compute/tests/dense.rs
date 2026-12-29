//! The placement of the dense weights and the reads of the model's files.

#[path = "fixtures/qwen4.rs"]
mod fixture;

use fixture::{model, Files};
use lwie_qwen4_metal::dense::{Layout, Part, ALIGNMENT};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::memory::{Limits, Parts, Plan, EXPERT_BYTES};
use lwie_qwen4_metal::{gguf, qwen4};
use std::collections::HashSet;
use std::os::unix::fs::FileExt;

#[test]
fn every_dense_tensor_has_one_place() {
    let files = Files::new(&model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    let layout = Layout::new(&bound.trunk);

    let placed: HashSet<_> = layout
        .placements
        .iter()
        .map(|place| place.tensor.name.as_str())
        .collect();
    assert_eq!(placed.len(), layout.placements.len());
    let streamed = |name: &str| {
        name.contains("_exps.")
            || name == "per_layer_token_embd.weight"
            || name.starts_with("blk.40.")
    };
    let expected: HashSet<_> = directory
        .tensors
        .iter()
        .map(|tensor| tensor.name.as_str())
        .filter(|name| !streamed(name))
        .collect();
    assert_eq!(placed, expected);

    let mut ends = [0; Part::ALL.len()];
    for place in &layout.placements {
        assert_eq!(place.offset % ALIGNMENT, 0);
        assert!(
            place.offset >= ends[place.part as usize],
            "{} overlaps",
            place.tensor.name
        );
        ends[place.part as usize] = place.offset + place.tensor.bytes;
    }
    assert_eq!(ends, layout.bytes);
    let stored: u64 = layout
        .placements
        .iter()
        .map(|place| place.tensor.bytes)
        .sum();
    assert_eq!(stored, 2_463_085_056);
    assert!(layout.total() - stored < 1 << 20);
}

#[test]
fn an_expert_has_the_bytes_of_a_slot() {
    let files = Files::new(&model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    let experts = &bound.trunk.layers[0].experts;
    let bytes: u64 = [experts.gate, experts.up, experts.down]
        .iter()
        .map(|tensor| tensor.bytes)
        .sum();
    assert_eq!(bytes, qwen4::EXPERTS * EXPERT_BYTES);
}

/// The plan of the supported file with the default settings.
#[test]
fn the_plan_of_the_file() {
    let files = Files::new(&model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    let plan = Plan::new(
        Limits::default(),
        Parts::planned(Layout::new(&bound.trunk).total()),
    )
    .unwrap();
    assert_eq!((plan.slots(0), plan.slots(131_072)), (9376, 8526));
}

#[test]
fn a_read_returns_the_span_of_its_tensor() {
    let files = Files::new(&model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    // One tensor of each file.
    for tensor in [bound.trunk.output_mix.norm, bound.trunk.ngram.table] {
        let path = &directory.parts[tensor.part].path;
        let bytes: Vec<u8> = (0..64).collect();
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .write_all_at(&bytes, tensor.offset + 100)
            .unwrap();
        let reader = ModelFiles::open(&directory).unwrap();
        let mut found = vec![255; 66];
        reader.read(tensor, 99, &mut found).unwrap();
        assert_eq!(found[0], 0);
        assert_eq!(found[1..65], bytes);
        assert_eq!(found[65], 0);
        for start in [tensor.bytes - 65, u64::MAX] {
            let error = reader
                .read(tensor, start, &mut found)
                .unwrap_err()
                .to_string();
            assert!(error.contains(&tensor.name), "{error}");
        }
    }
}

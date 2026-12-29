use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::gguf::{self, Directory};
use lwie_qwen4_metal::qwen4::{bind, Mixer};
use lwie_qwen4_metal::reference::Config;
use std::fs;
use std::path::Path;

#[path = "fixtures/qwen4.rs"]
mod fixture;
use fixture::{model, Contents, Entry, Files, Meta, CHECKED};

/// The Qwen3.5 module's own reader. It uses only the standard library.
#[path = "../../../qwen3.5/compute/src/gguf.rs"]
#[allow(dead_code, clippy::all)]
mod qwen35_gguf;

fn check(path: &Path) -> Result<Directory, String> {
    let directory = gguf::open(path).map_err(|error| error.to_string())?;
    bind(&directory).map_err(|error| error.to_string())?;
    Ok(directory)
}

/// Applies `change` to the supported model and requires an error with every needle.
fn rejected(change: impl FnOnce(&mut [Contents; 2]), needles: &[&str]) {
    let mut model = model();
    change(&mut model);
    let error = check(&Files::new(&model).first()).expect_err("an invalid model was accepted");
    for needle in needles {
        assert!(error.contains(needle), "{needle:?} is not in {error:?}");
    }
}

#[test]
fn the_supported_model_binds_from_two_files() {
    let files = Files::new(&model());
    let directory = check(&files.first()).unwrap();
    assert_eq!(directory.tensors.len(), 912);
    assert_eq!(directory.parts[1].path, files.second());
    let layout = bind(&directory).unwrap();
    assert_eq!(layout.trunk.layers.len(), 40);
    for (index, layer) in layout.trunk.layers.iter().enumerate() {
        assert_eq!(matches!(layer.mixer, Mixer::Attention(_)), index % 4 == 3);
    }
    assert_eq!(layout.trunk.ngram.table.part, 1);
    assert_eq!(
        layout.trunk.ngram.layer_multipliers,
        [23703573157769, 20109073645365, 8052911324071]
    );
    assert_eq!(layout.trunk.ngram.head_offsets[15], 150002747);
    assert_eq!(layout.recurrent_layers.iter().sum::<u64>(), 30);
    assert_eq!(layout.compress_ratios[39..], [4, 4]);
    assert_eq!(layout.prediction.experts.gate.format, Format::Q5_K);
}

/// `enum ggml_type` stores each format under this code, as the real file does.
#[test]
fn the_type_codes_are_those_of_ggml() {
    for (code, format) in [
        (0, Format::F32),
        (1, Format::F16),
        (8, Format::Q8_0),
        (12, Format::Q4_K),
        (13, Format::Q5_K),
        (14, Format::Q6_K),
        (20, Format::IQ4_NL),
        (23, Format::IQ4_XS),
        (30, Format::BF16),
    ] {
        assert_eq!(gguf::format(code), Some(format));
    }
    // Q8_K, which the file does not use.
    assert_eq!(gguf::format(15), None);
}

/// Sizes that issue #41 took from the real files.
#[test]
fn the_sizes_equal_those_of_the_real_files() {
    let files = Files::new(&model());
    let directory = check(&files.first()).unwrap();
    let sum = |prefix: &str| {
        directory
            .tensors
            .iter()
            .filter(|tensor| tensor.part == 0 && tensor.name.starts_with(prefix))
            .map(|tensor| tensor.bytes)
            .sum::<u64>()
    };
    // The second file holds one tensor and the split keys, so its size is exact.
    assert_eq!(directory.parts[1].bytes, 11_520_258_240);
    // The first also holds the tokenizer: 11.0 MB remain for its header.
    assert_eq!(20_516_282_464 - sum(""), 11_006_560);
    assert_eq!(sum("blk.40.") >> 20, 566);
    let experts = |name: &str| {
        directory
            .tensors
            .iter()
            .find(|tensor| tensor.name == format!("blk.0.ffn_{name}_exps.weight"))
            .unwrap()
            .bytes
            / 256
    };
    assert_eq!(experts("gate") + experts("up") + experts("down"), 1_703_936);
}

#[test]
fn the_order_of_the_tensors_does_not_matter() {
    let mut model = model();
    model[0].tensors.reverse();
    check(&Files::new(&model).first()).unwrap();
}

#[test]
fn a_missing_or_extra_tensor_is_named() {
    for name in [
        "blk.7.indexer.k_proj.weight",
        "blk.40.nextn.enorm.weight",
        "output_hc_up.weight",
    ] {
        rejected(
            |model| model[0].tensors.retain(|entry| entry.name != name),
            &["Missing tensor", name, "expected ["],
        );
    }
    let extra = |name: &str| Entry {
        name: name.into(),
        dimensions: vec![32],
        kind: "F32",
    };
    rejected(
        |model| model[0].tensors.push(extra("blk.3.extra")),
        &["Unexpected tensor blk.3.extra"],
    );
    rejected(
        |model| model[0].tensors.push(extra("blk.40.extra")),
        &["Unexpected tensor blk.40.extra"],
    );
}

#[test]
fn a_wrong_type_or_shape_is_named_with_the_expected_one() {
    rejected(
        |model| model[0].tensor("blk.3.attn_q.weight").kind = "Q6_K",
        &["blk.3.attn_q.weight", "Q6_K", "expected [2048, 8192] Q8_0"],
    );
    rejected(
        |model| model[0].tensor("blk.40.attn_q.weight").kind = "Q8_0",
        &["blk.40.attn_q.weight", "expected [2048, 8192] Q5_K"],
    );
    rejected(
        |model| model[0].tensor("blk.0.ffn_down_exps.weight").dimensions = vec![2048, 512, 256],
        &[
            "blk.0.ffn_down_exps.weight",
            "expected [512, 2048, 256] Q4_K",
        ],
    );
    rejected(
        |model| model[0].tensor("blk.0.ssm_out.weight").kind = "Q4_0",
        &["blk.0.ssm_out.weight", "unsupported GGUF type 2"],
    );
    rejected(
        |model| model[0].tensor("output.weight").dimensions[0] = 2047,
        &["output.weight", "unsupported dimensions"],
    );
}

#[test]
fn a_duplicate_is_named_in_one_file_and_across_both() {
    rejected(
        |model| {
            let copy = model[0].tensor("blk.0.ssm_a").clone();
            model[0].tensors.push(copy);
        },
        &["Duplicate tensor blk.0.ssm_a"],
    );
    rejected(
        |model| {
            let copy = model[0].tensor("blk.0.ssm_a").clone();
            model[1].tensors.push(copy);
        },
        &["Duplicate tensor blk.0.ssm_a"],
    );
    rejected(
        |model| {
            let entry = model[0].metadata[1].clone();
            model[0].metadata.push(entry);
        },
        &["Duplicate metadata qwen4exp.block_count"],
    );
}

#[test]
fn a_missing_second_file_is_named() {
    let files = Files::new(&model());
    fs::remove_file(files.second()).unwrap();
    let error = check(&files.first()).unwrap_err();
    assert!(error.contains("Missing the second file"), "{error}");
    assert!(error.contains(files.second().to_str().unwrap()), "{error}");
}

#[test]
fn the_split_keys_are_checked_in_both_files() {
    for part in 0..2 {
        let file = format!("model-0000{}-of-00002.gguf", part + 1);
        rejected(
            |model| model[part].set("split.count", Meta::U16(3)),
            &[&file, "split.count is 3; expected 2"],
        );
        rejected(
            |model| model[part].set("split.no", Meta::U16(5)),
            &[&file, "split.no is 5; expected"],
        );
        for key in ["split.no", "split.count", "split.tensors.count"] {
            rejected(
                |model| model[part].unset(key),
                &[&file, "Missing metadata", key],
            );
        }
    }
    rejected(
        |model| model[1].set("split.tensors.count", Meta::I32(911)),
        &["split.tensors.count is 911"],
    );
    rejected(
        |model| {
            model[0].set("split.tensors.count", Meta::I32(911));
            model[1].set("split.tensors.count", Meta::I32(911));
        },
        &["split.tensors.count is 911; expected 912"],
    );
}

#[test]
fn the_second_file_alone_points_to_the_first() {
    let error = check(&Files::new(&model()).second()).unwrap_err();
    assert!(
        error.contains("split.no is 1; expected 0. Open the first file"),
        "{error}"
    );
}

#[test]
fn a_tensor_in_the_wrong_file_is_named() {
    rejected(
        |model| {
            let moved = model[0].tensors.pop().unwrap();
            model[1].tensors.push(moved);
        },
        &["blk.40.nextn.hc_head_norm.weight is in the wrong file"],
    );
}

#[test]
fn each_checked_key_is_named_when_wrong_or_missing() {
    for (key, value) in CHECKED {
        let key = format!("qwen4exp.{key}");
        let expected = format!("expected {value}");
        let wrong = format!("{key} is {};", value + 1);
        rejected(
            |model| model[0].set(&key, Meta::U32(value + 1)),
            &[&wrong, &expected],
        );
        rejected(|model| model[0].unset(&key), &[&key, "missing", &expected]);
    }
    rejected(
        |model| model[0].set("qwen4exp.rope.freq_base", Meta::F32(1e6)),
        &["qwen4exp.rope.freq_base is 1000000; expected 10000000"],
    );
    rejected(
        |model| model[0].set("qwen4exp.ple.layers", Meta::I32s(vec![1, 5])),
        &["qwen4exp.ple.layers is [1, 5]; expected 1"],
    );
}

#[test]
fn each_kept_array_needs_its_length() {
    for (key, length) in [
        ("ple.layer_multipliers", 3),
        ("ple.head_offsets", 16),
        ("ple.head_vocab_sizes", 16),
        ("attention.recurrent_layers", 41),
        ("attention.compress_ratios", 41),
    ] {
        let key = format!("qwen4exp.{key}");
        let expected = format!("expected {length} integers");
        rejected(
            |model| model[0].set(&key, Meta::U64s(vec![1; length + 1])),
            &[&key, &expected],
        );
        rejected(
            |model| model[0].set(&key, Meta::I32s(vec![-1; length])),
            &[&key, &expected],
        );
        rejected(|model| model[0].unset(&key), &[&key, "missing", &expected]);
    }
}

#[test]
fn the_reference_accepts_only_the_keys_its_formulas_use() {
    let config = |change: &dyn Fn(&mut Contents)| {
        let mut model = model();
        change(&mut model[0]);
        let files = Files::new(&model);
        Config::supported(&check(&files.first()).unwrap()).map_err(|error| error.to_string())
    };
    let supported = config(&|_| {}).unwrap();
    assert_eq!(
        (supported.epsilon, supported.pool, supported.budget),
        (1e-6, 4, 2048)
    );
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", Meta::F32(1e-5)),
        ("rope.dimension_sections", Meta::I32s(vec![11, 11, 0, 10])),
        ("attention.recurrent_layers", Meta::I32s(vec![1; 41])),
        ("attention.compress_ratios", Meta::I32s(vec![0; 41])),
    ] {
        let key = format!("qwen4exp.{key}");
        let error = config(&|contents| contents.set(&key, value.clone())).unwrap_err();
        assert!(
            error.contains(&key) && error.contains("expected"),
            "{error}"
        );
    }
    // Keys that the supported file does without.
    for (key, value, accepted) in [
        ("expert_weights_scale", Meta::F32(1.0), true),
        ("expert_weights_scale", Meta::F32(2.0), false),
        ("expert_gating_func", Meta::U32(1), true),
        ("expert_gating_func", Meta::U32(2), false),
        ("attention.scale", Meta::F32(0.5), false),
        ("rope.scaling.factor", Meta::F32(4.0), false),
        ("rope.scaling.type", Meta::Text("yarn".into()), false),
    ] {
        let key = format!("qwen4exp.{key}");
        let result = config(&|contents| contents.metadata.push((key.clone(), value.clone())));
        assert_eq!(result.is_ok(), accepted, "{key}: {result:?}");
    }
}

#[test]
fn a_file_without_the_prediction_block_is_refused_with_the_reason() {
    let without = |model: &mut [Contents; 2]| {
        model[0]
            .tensors
            .retain(|entry| !entry.name.starts_with("blk.40."))
    };
    let reason = "includes the model's own prediction block, blk.40, and this module requires it";
    rejected(without, &[reason]);
    // A file exported without it also declares 40 blocks.
    rejected(
        |model| {
            without(model);
            model[0].set("qwen4exp.block_count", Meta::U32(40));
            model[0].unset("qwen4exp.nextn_predict_layers");
        },
        &[reason],
    );
}

#[test]
fn another_architecture_is_refused_by_name() {
    rejected(
        |model| model[0].set("general.architecture", Meta::Text("qwen4".into())),
        &["general.architecture has qwen4; this module expects qwen4exp"],
    );
    // A Qwen3.5 file: one part, without split keys.
    rejected(
        |model| {
            model[0].metadata = vec![
                ("general.architecture".into(), Meta::Text("qwen35".into())),
                ("general.file_type".into(), Meta::U32(7)),
            ];
            model[0].tensors.truncate(1);
        },
        &["general.architecture has qwen35; this module expects qwen4exp"],
    );
}

#[test]
fn the_qwen35_reader_refuses_the_qwen4_file() {
    let files = Files::new(&model());
    let file = fs::File::open(files.first()).unwrap();
    let bytes = file.metadata().unwrap().len();
    let error = qwen35_gguf::inspect(std::io::BufReader::new(file), bytes).unwrap_err();
    assert!(
        error.to_string().contains("LWIE requires Qwen3.5 GGUF"),
        "{error}"
    );
}

#[test]
fn renaming_both_files_keeps_the_result() {
    let original = check(&Files::new(&model()).first()).unwrap();
    let files = Files::named(&model(), "Otro nombre.v2");
    let renamed = check(&files.path("Otro nombre.v2-00001-of-00002.gguf")).unwrap();
    assert_eq!(renamed.tensors, original.tensors);
    assert_eq!(renamed.metadata, original.metadata);
}

#[test]
fn a_first_file_without_its_suffix_explains_the_names_needed() {
    let files = Files::new(&model());
    let plain = files.path("plain.gguf");
    fs::rename(files.first(), &plain).unwrap();
    let error = check(&plain).unwrap_err();
    assert!(
        error.contains("-00001-of-00002.gguf") && error.contains("-00002-of-00002.gguf"),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
fn a_symbolic_link_finds_the_second_file_beside_its_target() {
    let files = Files::new(&model());
    let link = files.path("link.gguf");
    std::os::unix::fs::symlink(files.first(), &link).unwrap();
    check(&link).unwrap();
}

#[test]
fn every_tensor_lies_inside_its_file_and_none_overlap() {
    let directory = check(&Files::new(&model()).first()).unwrap();
    for (index, part) in directory.parts.iter().enumerate() {
        let mut spans: Vec<_> = directory
            .tensors
            .iter()
            .filter(|tensor| tensor.part == index)
            .map(|tensor| (tensor.offset, tensor.offset + tensor.bytes))
            .collect();
        spans.sort_unstable();
        assert!(spans[0].0 >= part.data_offset);
        assert!(spans.last().unwrap().1 <= part.bytes);
        assert!(spans.windows(2).all(|pair| pair[0].1 <= pair[1].0));
    }
    rejected(
        |model| model[0].cut = 32,
        &["blk.40.nextn.hc_head_norm.weight extends past the file"],
    );
    rejected(
        |model| model[1].cut = 1,
        &["per_layer_token_embd.weight extends past the file"],
    );
    rejected(
        |model| model[0].overlap = 32,
        &["Tensors blk.40.nextn.hc_head_up.weight and blk.40.nextn.hc_head_norm.weight overlap"],
    );
}

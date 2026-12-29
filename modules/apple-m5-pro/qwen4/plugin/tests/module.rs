//! Calls the module through its exported entry, as the SDK does.

use compute::memory::{Limits, Parts, Plan};
use lwie_module_api::{Fault, FaultKind, Instance};
use lwie_module_qwen4::{find_draft, lwie_module_v1, report, uses_file};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;

#[path = "../../compute/tests/fixtures/qwen4.rs"]
mod fixture;
use fixture::{model, Files, Meta};
#[path = "../../compute/tests/fixtures/draft/mod.rs"]
mod draft_fixture;
mod vocabulary;
#[path = "vocabulary/file.rs"]
mod vocabulary_file;

fn instance() -> Instance {
    // SAFETY: the entry is linked into this test and outlives the instance.
    unsafe { Instance::new(lwie_module_v1) }
}

fn call(request: Value) -> Result<Value, Fault> {
    instance().control(&request)
}

/// What the SDK sends before it retires the current model.
fn validate(path: &Path, settings: Value) -> Value {
    json!({"op":"validate","path":path,"settings":settings,"template":"qwen4","generation":{
        "temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.0,"seed":null,
        "presence_penalty":0,"frequency_penalty":0,"repeat_penalty":1,"max_tokens":100}})
}

#[test]
fn the_module_describes_itself() {
    let found = call(json!({"op":"describe"})).unwrap();
    assert_eq!(found["id"], "apple-m5-pro/qwen4");
    assert_eq!(found["hardware"], "Apple M5 Pro");
    assert_eq!(found["architecture"], "qwen4exp");
    assert_eq!(found["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(found["options"].as_object().unwrap().len(), 10);
    let context = &found["options"]["context"];
    assert_eq!(context["default"], 131072);
    assert_eq!(context["minimum"], 2);
    assert_eq!(context["maximum"], 1048576);
    assert_eq!(context["scope"], "load");
    let defaults = [
        ("memory_ceiling", json!(20_030_000_000_u64)),
        ("short_saving", json!(384_000_000)),
        ("stream_embedding", json!(true)),
        ("stream_draft", json!(true)),
        ("image_reserve", json!(901_939_200)),
        ("draft", json!("auto")),
        ("prefix_snapshots", json!(1)),
        ("expert_uses", json!("auto")),
        ("lookup", json!(3)),
    ];
    for (name, value) in defaults {
        assert_eq!(found["options"][name]["default"], value);
        assert_eq!(found["options"][name]["scope"], "load");
    }
}

/// Without a model, a load with settings that pass fails for the missing file.
#[test]
fn every_number_is_accepted_as_described() {
    let options = call(json!({"op":"describe"})).unwrap()["options"].take();
    let mut count = 0;
    for (name, option) in options.as_object().unwrap() {
        let bound = |key: &str| option[key].as_u64();
        let (Some(least), Some(most)) = (bound("minimum"), bound("maximum")) else {
            continue;
        };
        count += 1;
        // Both ends, one step outside, what turns the setting off and the gap after it.
        let off = bound("disabled");
        let mut tried = vec![json!(-1), json!(0.5), json!(0)];
        tried.extend([least.saturating_sub(1), least, least + 1, most, most + 1].map(|n| json!(n)));
        tried.extend(off.into_iter().flat_map(|n| [json!(n), json!(n + 1)]));
        for value in tried {
            let number = value.as_u64();
            let inside = number.is_some_and(|n| (least..=most).contains(&n));
            let stated = inside || off.is_some() && number == off;
            let error = call(validate(Path::new("missing.gguf"), json!({name:value}))).unwrap_err();
            assert_eq!(
                error.message.contains("missing.gguf"),
                stated,
                "{name} {value}: {error}"
            );
        }
    }
    assert_eq!(count, 6);
    // What the listing of the settings prints.
    let lookup = &options["lookup"];
    assert_eq!([&lookup["minimum"], &lookup["disabled"]], [3, 0]);
    let help = lookup["help"].as_str().unwrap();
    assert!(help.contains("(3 to 64). 0 copies none"), "{help}");
}

#[test]
fn a_probe_fingerprints_the_header_of_the_first_file() {
    let files = Files::new(&model());
    let path = files.first();
    let found = call(json!({"op":"probe","path":path})).unwrap();
    assert_eq!(found["tensor_count"], 912);
    let sizes = [&path, &files.second()].map(|p| p.metadata().unwrap().len());
    assert_eq!(found["bytes"], sizes[0] + sizes[1]);

    let directory = compute::gguf::open(&path).unwrap();
    let mut header = vec![0; directory.parts[0].data_offset as usize];
    std::io::Read::read_exact(&mut std::fs::File::open(&path).unwrap(), &mut header).unwrap();
    assert_eq!(
        found["header_sha256"],
        format!("{:x}", Sha256::digest(&header))
    );

    let renamed = Files::named(&model(), "renamed");
    let again =
        call(json!({"op":"probe","path":renamed.path("renamed-00001-of-00002.gguf")})).unwrap();
    assert_eq!(again, found);
}

#[test]
fn a_probe_reports_the_reader_and_binder_errors() {
    let mut wrong = model();
    wrong[0].set("qwen4exp.block_count", Meta::U32(48));
    let files = Files::new(&wrong);
    let error = call(json!({"op":"probe","path":files.first()})).unwrap_err();
    assert!(
        error.message.contains("block_count is 48; expected 41"),
        "{error}"
    );
    let error = call(json!({"op":"probe","path":"missing.gguf"})).unwrap_err();
    assert!(error.message.contains("missing.gguf"), "{error}");
}

#[test]
fn a_report_holds_the_parts_and_the_slots() {
    let found = report(&Plan::new(Limits::default(), Parts::planned(2_463_085_056)).unwrap());
    assert_eq!(found["parts"]["dense"], 2_463_085_056_u64);
    assert_eq!(found["parts"].as_object().unwrap().len(), 7);
    assert_eq!(found["key_value_extent_bytes"], 45_219_840);
    assert_eq!(
        found["expert_slots"],
        json!({"empty_context":9376,"full_context":8526})
    );
}

#[test]
fn a_model_that_cannot_load_is_refused_before_the_current_one_goes() {
    let files = Files::new(&vocabulary_file::spelled(&vocabulary::reduced()));
    call(validate(&files.first(), json!({}))).unwrap();
    let damaged = files.path("damaged-draft");
    std::fs::create_dir(&damaged).unwrap();
    std::fs::write(damaged.join("config.json"), "{}").unwrap();
    for (settings, needle) in [
        (
            json!({"context":1_048_576,"memory_ceiling":12_000_000_000_u64}),
            "1048576 tokens",
        ),
        (json!({"memory_ceiling":1}), "does not hold the fixed parts"),
        (json!({"prefix_snapshots":9}), "0 to 8"),
        (
            json!({"draft":files.path("missing-draft")}),
            "missing-draft",
        ),
        (json!({"draft":damaged}), "damaged-draft"),
    ] {
        let error = call(validate(&files.first(), settings)).unwrap_err();
        assert!(error.message.contains(needle), "{error}");
        assert_eq!(error.kind, FaultKind::Invalid);
    }
    let error = call(validate(Path::new("missing.gguf"), json!({}))).unwrap_err();
    assert!(error.message.contains("missing.gguf"), "{error}");

    let mut request = validate(&files.first(), json!({}));
    request["template"] = json!("qwen35");
    assert!(call(request)
        .unwrap_err()
        .message
        .contains("chat template qwen4"));
    let mut request = validate(&files.first(), json!({}));
    request["generation"]["repeat_penalty"] = json!(0);
    assert!(call(request)
        .unwrap_err()
        .message
        .contains("repetition_penalty"));

    // This one has the placeholder of a tokenizer.
    let untold = Files::named(&model(), "untold");
    let error = call(validate(
        &untold.path("untold-00001-of-00002.gguf"),
        json!({}),
    ))
    .unwrap_err();
    assert!(error.message.contains("is not spelled in bytes"), "{error}");
}

/// Apple silicon would read the weights here, and the fixture has none.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[test]
fn a_load_takes_what_the_validation_left() {
    let files = Files::new(&vocabulary_file::spelled(&vocabulary::reduced()));
    let mut module = instance();
    let load = json!({"op":"load"});
    assert!(module
        .control(&load)
        .unwrap_err()
        .message
        .contains("Validate"));
    module
        .control(&validate(&files.first(), json!({})))
        .unwrap();
    // It needs the files no more.
    drop(files);
    assert!(module
        .control(&load)
        .unwrap_err()
        .message
        .contains("M5 Pro"));
}

#[test]
fn a_draft_is_found_beside_the_model_or_by_name() {
    let folder = draft_fixture::Folder::new(&draft_fixture::draft(5));
    let model = folder.0.join("model-00001-of-00002.gguf");
    std::fs::write(&model, "").unwrap();
    let none = |setting| find_draft(&model, setting).unwrap().unwrap_err();
    assert_eq!(none("auto"), "Place dflash2 beside the model");
    assert_eq!(none("off"), "Disabled by draft=off");
    let named = find_draft(&model, folder.0.to_str().unwrap());
    assert_eq!(named.unwrap().unwrap().1.layers, 5);
    // A named folder has to load.
    assert!(find_draft(&model, "missing").is_err());

    let beside = folder.0.join("dflash2");
    std::fs::create_dir(&beside).unwrap();
    for name in ["config.json", "model.safetensors"] {
        std::fs::rename(folder.0.join(name), beside.join(name)).unwrap();
    }
    assert_eq!(find_draft(&model, "auto").unwrap().unwrap().0, beside);
    let links = folder.0.join("links");
    std::fs::create_dir(&links).unwrap();
    let link = links.join("model-00001-of-00002.gguf");
    std::os::unix::fs::symlink(&model, &link).unwrap();
    let found = find_draft(&link, "auto").unwrap().unwrap().0;
    assert_eq!(found, beside.canonicalize().unwrap());

    std::fs::remove_file(beside.join("model.safetensors")).unwrap();
    let error = find_draft(&model, "auto").unwrap_err().to_string();
    assert!(error.contains("is missing"), "{error}");
}

#[test]
fn the_uses_stay_in_the_directory_of_the_service() {
    let (service, header) = (std::env::temp_dir(), "0123456789abcdef".repeat(4));
    let missing = service.join("missing-service");
    let file = |setting, folder| uses_file(setting, folder, &header);
    let kept = service.join("qwen4-0123456789abcdef.uses");
    assert_eq!(file("auto", Some(&service)), Some(kept));
    assert_eq!(file("auto", Some(&missing)), None);
    assert_eq!(file("auto", Some(Path::new("."))), None);
    assert_eq!(file("auto", None), None);
    assert_eq!(file("off", Some(&service)), None);
    assert_eq!(file("uses.bin", None), Some("uses.bin".into()));
}

#[test]
fn settings_are_checked_first() {
    for (settings, needle) in [
        (json!({"context":1}), "2 to 1048576"),
        (json!({"context":1048577}), "2 to 1048576"),
        (json!({"context":"long"}), "Invalid context"),
        (json!({"memory_ceiling":0}), "Invalid memory_ceiling"),
        (json!({"image_reserve":-1}), "Invalid image_reserve"),
        (json!({"draft":""}), "auto, off or a folder"),
        (json!({"expert_uses":""}), "auto, off or a file"),
        (json!({"lookup":2}), "(3 to 64). 0 copies none"),
        (json!({"lookup":65}), "(3 to 64). 0 copies none"),
        (json!({"typo":1}), "typo"),
        (json!(null), "Expected module settings"),
    ] {
        let error = call(validate(Path::new("model.gguf"), settings)).unwrap_err();
        assert!(error.message.contains(needle), "{error}");
        assert_eq!(error.kind, FaultKind::Invalid);
    }
    let accepted = json!({"context":4096,"memory_ceiling":20_000_000_000_u64,"short_saving":374_000_000,"stream_embedding":true,"stream_draft":true,"image_reserve":0,"draft":"off","expert_uses":"uses.bin","lookup":3});
    let files = Files::new(&vocabulary_file::spelled(&vocabulary::reduced()));
    call(validate(&files.first(), accepted)).unwrap();
}

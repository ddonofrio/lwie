//! Calls the module through its exported entry, as the SDK does.

use lwie_module_api::Instance;
use lwie_module_qwen4::{lwie_module_v1, UNAVAILABLE};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[path = "../../compute/tests/fixtures/qwen4.rs"]
mod fixture;
use fixture::{model, Files, Meta};

fn call(request: Value) -> Result<Value, String> {
    // SAFETY: the entry is linked into this test and outlives the instance.
    unsafe { Instance::new(lwie_module_v1) }.control(&request)
}

#[test]
fn the_module_describes_itself() {
    let found = call(json!({"op":"describe"})).unwrap();
    assert_eq!(found["id"], "apple-m5-pro/qwen4");
    assert_eq!(found["hardware"], "Apple M5 Pro");
    assert_eq!(found["architecture"], "qwen4exp");
    assert_eq!(found["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(found["options"].as_object().unwrap().len(), 1);
    let context = &found["options"]["context"];
    assert_eq!(context["default"], 131072);
    assert_eq!(context["minimum"], 2);
    assert_eq!(context["maximum"], 1048576);
    assert_eq!(context["scope"], "load");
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
    assert!(error.contains("block_count is 48; expected 41"), "{error}");
    let error = call(json!({"op":"probe","path":"missing.gguf"})).unwrap_err();
    assert!(error.contains("missing.gguf"), "{error}");
}

#[test]
fn execution_returns_one_clear_error() {
    let settings = json!({"context":131072});
    for request in [
        json!({"op":"validate","settings":settings,"template":"qwen4"}),
        json!({"op":"load","path":"model.gguf","settings":settings}),
    ] {
        assert_eq!(call(request).unwrap_err(), UNAVAILABLE);
    }
}

#[test]
fn settings_are_checked_first() {
    for (settings, needle) in [
        (json!({"context":1}), "between 2 and 1048576"),
        (json!({"context":1048577}), "between 2 and 1048576"),
        (json!({"context":"long"}), "between 2 and 1048576"),
        (json!({"typo":1}), "typo"),
        (json!(null), "Expected module settings"),
    ] {
        let error = call(json!({"op":"load","path":"model.gguf","settings":settings})).unwrap_err();
        assert!(error.contains(needle), "{error}");
    }
}

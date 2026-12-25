use super::*;
use lwie_module_api::{Emit, Module};
use std::cell::Cell;

thread_local! { static LIVE:Cell<u32>=const{Cell::new(0)}; }
struct TestModel;
impl Drop for TestModel {
    fn drop(&mut self) {
        LIVE.set(LIVE.get() - 1)
    }
}
impl Module for TestModel {
    fn describe() -> Value {
        json!({"hardware":"Test","id":"test/chip","architecture":"qwen35","version":"0.0.1",
            "options":{"context":{"scope":"load","default":100},"threshold":{"scope":"session","default":4}}})
    }
    fn probe(path: &str) -> Result<Value> {
        if path.ends_with("bad.gguf") {
            return Err("tensor mismatch".into());
        }
        let i = usize::from(path.ends_with("second.gguf"));
        Ok(json!({"header_sha256":profiles()[i].header_sha256}))
    }
    fn validate(settings: &Value, _: &str) -> Result<()> {
        if settings["threshold"] == 0 {
            return Err("invalid threshold".into());
        }
        Ok(())
    }
    fn load(_: &str, _: &Value) -> Result<Self> {
        assert_eq!(LIVE.get(), 0, "previous model must release first");
        LIVE.set(1);
        Ok(Self)
    }
    fn run(&mut self, r: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        if r["module"]["threshold"] == 0 {
            return Err("invalid threshold".into());
        }
        for &id in ids {
            emit.token(id, b"ok");
        }
        if r["whole"] == true {
            return Ok(r.clone());
        }
        Ok(r["generation"].clone())
    }
}
lwie_module_api::export_module!(TestModel);
fn engine() -> Engine {
    Engine {
        device: "Test".into(),
        roots: vec![],
        sources: vec![Source::Fixture(lwie_module_v1)],
        profiles: profiles(),
        active: None,
    }
}
#[test]
fn replace_only_after_probe_and_release_before_loading_again() {
    let mut e = engine();
    assert!(e.run(&json!({}), &[], &mut |_, _| true).is_err());
    let first = e.load("first.gguf", &json!({})).unwrap();
    assert_eq!(first["profile"], "omnicoder-9b");
    assert_eq!(first["settings"]["temperature"], 0.6);
    assert!(e.load("bad.gguf", &json!({})).is_err());
    assert_eq!(e.info().unwrap()["profile"], "omnicoder-9b");
    assert!(e.load("first.gguf", &json!({})).unwrap()["reused"]
        .as_bool()
        .unwrap());
    let second = e.load("second.gguf", &json!({})).unwrap();
    assert_eq!(second["module"], first["module"]);
    assert_eq!(second["profile"], "qwen3.5-9b");
    assert_eq!(second["settings"]["temperature"], 1.0);
    assert!(e.eject());
    assert!(!e.eject());
    assert_eq!(LIVE.get(), 0);
}

#[test]
fn updates_are_atomic_and_request_overrides_are_temporary() {
    let mut e = engine();
    e.load("a.gguf", &json!({"top_k":28})).unwrap();
    e.set(&json!({"threshold":6,"top_k":24})).unwrap();
    assert!(e.set(&json!({"threshold":0,"top_k":32})).is_err());
    assert!(e.set(&json!({"context":101})).is_err());
    let mut emitted = vec![];
    let result = e
        .run(
            &json!({"overrides":{"top_k":4,"enable_thinking":false}}),
            &[1, 2],
            &mut |id, _| {
                emitted.push(id);
                true
            },
        )
        .unwrap();
    assert_eq!(result["top_k"], 4);
    assert_eq!(emitted, vec![1, 2]);
    assert_eq!(result["enable_thinking"], false);
    let unchanged = e.info().unwrap();
    assert_eq!(unchanged["settings"]["top_k"], 24);
    assert_eq!(unchanged["settings"]["enable_thinking"], true);
    assert_eq!(unchanged["settings"]["threshold"], 6);
    assert_eq!(unchanged["options"]["threshold"]["default"], 4);
    assert_eq!(unchanged["sources"]["top_k"], "session");
    assert!(e
        .run(&json!({"overrides":{"threshold":6}}), &[], &mut |_, _| true)
        .is_err());
    assert!(e.set(&json!({"temperature":-2})).is_err());
    e.reset().unwrap();
    assert_eq!(e.info().unwrap()["settings"]["top_k"], 28);
}
#[test]
fn file_names_cannot_resolve_unknown_metadata_or_incompatible_devices() {
    let mut e = engine();
    e.profiles.clear();
    assert!(e.load("omnicoder-9b.gguf", &json!({})).is_err());
    e.profiles = profiles();
    e.device = "Another device".into();
    assert!(e.load("omnicoder-9b.gguf", &json!({})).is_err());
    assert_eq!(LIVE.get(), 0);
}

#[test]
fn rejected_settings_preserve_the_active_model_and_request_plans_show_sources() {
    let mut e = engine();
    e.load("a.gguf", &json!({})).unwrap();
    assert!(e.load("second.gguf", &json!({"threshold":0})).is_err());
    assert_eq!(e.info().unwrap()["profile"], "omnicoder-9b");
    let resolved = e.resolve(&json!({"temperature":0.2})).unwrap();
    assert_eq!(resolved["sources"]["temperature"], "request");
    assert_eq!(resolved["settings"]["temperature"], 0.2);
    assert_eq!(resolved["options"]["temperature"]["type"], "number");
    assert_eq!(resolved["options"]["top_k"]["maximum"], 128);
    assert_eq!(resolved["engine_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(e.info().unwrap()["sources"]["temperature"], "profile");
    assert!(e.load("second.gguf", &json!({"top_k":100})).is_err());
    assert_eq!(e.info().unwrap()["profile"], "omnicoder-9b");
}

#[test]
fn discovery_can_refresh_without_replacing_a_resident() {
    let mut e = engine();
    e.load("a.gguf", &json!({})).unwrap();
    let mut changed = engine();
    changed.profiles.push(changed.profiles[0].clone());
    e.replace_catalog(changed);
    assert!(e.inspect("b.gguf").is_err());
    assert_eq!(e.info().unwrap()["profile"], "omnicoder-9b");
    assert_eq!(LIVE.get(), 1);
}

struct Other(TestModel);
impl Module for Other {
    fn describe() -> Value {
        let mut d = TestModel::describe();
        d["id"] = json!("test/alternate");
        d["embeddings"] = json!({"dimensions":2,"pooling":["last"]});
        d
    }
    fn probe(_: &str) -> Result<Value> {
        Ok(json!({"header_sha256":profiles()[1].header_sha256}))
    }
    fn load(path: &str, settings: &Value) -> Result<Self> {
        TestModel::load(path, settings).map(Self)
    }
    fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        self.0.run(req, ids, emit)
    }
    fn embed(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        assert_eq!(req["module"]["threshold"], 4);
        for (index, text) in req["input"].as_array().into_iter().flatten().enumerate() {
            let n = text.as_str().unwrap().len() as f32;
            if !emit.vector(index as u32, &[3. * n, 4. * n]) {
                return Err("interrupted".into());
            }
        }
        Ok(json!({"prompt_tokens":ids.len(),"pooling":req["pooling"]}))
    }
}
unsafe extern "C" fn other(raw: *mut lwie_module_api::Frame) {
    // SAFETY: the host calls this fixture through the V1 entry contract.
    unsafe { lwie_module_api::serve::<Other>(raw) }
}
#[test]
fn replacement_can_select_another_module() {
    let mut e = engine();
    e.sources.push(Source::Fixture(other));
    e.load("a.gguf", &json!({})).unwrap();
    let next = e.load("bad.gguf", &json!({})).unwrap();
    assert_eq!(next["module"], "test/alternate");
    assert_eq!(next["profile"], "qwen3.5-9b");
    assert_eq!(LIVE.get(), 1);
}

#[test]
fn embeddings_need_a_capable_resident_and_arrive_exact_and_in_order() {
    let mut e = engine();
    e.sources.push(Source::Fixture(other));
    let request = json!({"input":["a","bb"],"pooling":"last","ignored":true});
    assert!(e.embed(&request, &[], &mut |_, _| true).is_err());
    e.load("a.gguf", &json!({})).unwrap();
    assert_eq!(
        e.embed(&request, &[], &mut |_, _| true),
        Err(EMBEDDINGS_UNSUPPORTED.to_owned())
    );
    let info = e.load("bad.gguf", &json!({})).unwrap();
    assert_eq!(info["embeddings"]["dimensions"], 2);
    let mut seen = vec![];
    let stats = e
        .embed(&request, &[], &mut |index, values| {
            seen.push((index, values.to_vec()));
            true
        })
        .unwrap();
    assert_eq!(seen, [(0, vec![3., 4.]), (1, vec![6., 8.])]);
    assert_eq!(stats["pooling"], "last");
    assert!(e.embed(&request, &[], &mut |_, _| false).is_err());
    // Generation still runs on the same resident afterwards.
    assert!(e.run(&json!({}), &[1], &mut |_, _| true).is_ok());
}

#[test]
fn a_module_learns_whether_the_seed_was_chosen() {
    let mut e = engine();
    e.load("a.gguf", &json!({})).unwrap();
    let mut seeded = |overrides: Value| {
        let request = json!({"whole":true,"seeded":"ignored","overrides":overrides});
        e.run(&request, &[], &mut |_, _| true).unwrap()["seeded"].clone()
    };
    assert_eq!(seeded(json!({})), false);
    assert_eq!(seeded(json!({"temperature":0.5})), false);
    // The profile's own value counts when a client asks for it.
    assert_eq!(seeded(json!({"seed":0})), true);
    e.set(&json!({"seed":7})).unwrap();
    let request = json!({"whole":true});
    let seen = e.run(&request, &[], &mut |_, _| true).unwrap();
    assert_eq!(seen["seeded"], true);
}

#[test]
fn a_profile_can_leave_the_seed_open() {
    let mut e = engine();
    e.profiles[0]
        .settings
        .as_object_mut()
        .unwrap()
        .remove("seed");
    let info = e.load("first.gguf", &json!({})).unwrap();
    assert!(info["settings"]["seed"].is_null() && info["options"]["seed"]["default"].is_null());
    let mut seen = |overrides: Value| {
        let request = json!({"whole":true,"overrides":overrides});
        let seen = e.run(&request, &[], &mut |_, _| true)?;
        Ok::<_, String>((seen["generation"]["seed"].clone(), seen["seeded"].clone()))
    };
    assert_eq!(seen(json!({})), Ok((Value::Null, json!(false))));
    assert_eq!(seen(json!({"seed":0})), Ok((json!(0), json!(true))));
    assert_eq!(seen(json!({"seed":null})), Ok((Value::Null, json!(false))));
    assert!(seen(json!({"seed":-1})).is_err());
    e.set(&json!({"seed":7})).unwrap();
    assert_eq!(e.info().unwrap()["settings"]["seed"], 7);
    // A profile with a seed keeps it.
    let info = e.load("second.gguf", &json!({})).unwrap();
    assert_eq!(info["settings"]["seed"], 0);
    assert!(e.set(&json!({"seed":null})).is_err());
}

/// The profile joins the bundled ones when its module generates.
#[test]
fn the_qwen4_profile_holds_the_launch_settings() {
    let profile: Profile =
        serde_json::from_str(include_str!("../../profiles/qwen4-35b-a3b.json")).unwrap();
    assert!(profiles().iter().all(|bundled| bundled.id != profile.id));
    let manifest =
        json!({"id":"apple-m5-pro/qwen4","options":{"context":{"scope":"load","default":131072}}});
    let config = configuration(&manifest, &profile).unwrap();
    assert_eq!(config["template"], "qwen4");
    let settings = &config["settings"];
    for (name, value) in [
        ("temperature", json!(1.0)),
        ("top_p", json!(0.95)),
        ("top_k", json!(20)),
        ("min_p", json!(0.0)),
        ("max_tokens", json!(131072)),
        ("seed", Value::Null),
        ("enable_thinking", json!(true)),
    ] {
        assert_eq!(settings[name], value);
    }
}

#[test]
fn normalization_gives_unit_length_and_keeps_zero() {
    let mut v = [3.0_f32, 4.0, 0.0];
    normalize(&mut v);
    assert_eq!(v, [0.6, 0.8, 0.0]);
    let mut zero = [0.0_f32; 4];
    normalize(&mut zero);
    assert_eq!(zero, [0.0; 4]);
}

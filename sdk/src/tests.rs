use super::*;
use lwie_module_api::{Counter, Emit, Module};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

thread_local! {
    static LIVE: Cell<u32> = const { Cell::new(0) };
    /// The operations that reached a module, in order.
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}
fn note(event: impl Into<String>) {
    LOG.with_borrow_mut(|log| log.push(event.into()));
}
fn events() -> Vec<String> {
    LOG.take()
}
struct TestModel(String);
impl Drop for TestModel {
    fn drop(&mut self) {
        note(format!("close {}", self.0));
        LIVE.set(LIVE.get() - 1)
    }
}
/// Fails for the generation setting that a sampler would refuse.
fn sampling(generation: &Value) -> Result<()> {
    if generation["repeat_penalty"] == 1.5 {
        return Err(Fault::invalid("refused sampling"));
    }
    Ok(())
}
impl Module for TestModel {
    type Prepared = (String, Value);
    fn describe() -> Value {
        json!({"hardware":"Test","id":"test/chip","architecture":"qwen35","version":"0.0.1",
            "options":{"context":{"scope":"load","default":100},"threshold":{"scope":"session","default":4},
                "draft":{"scope":"load","default":"auto"}}})
    }
    fn probe(path: &str) -> Result<Value> {
        if path.ends_with("bad.gguf") {
            return Err(Fault::invalid("tensor mismatch"));
        }
        let i = usize::from(path.ends_with("second.gguf"));
        Ok(json!({"header_sha256":profiles()[i].header_sha256}))
    }
    fn prepare(
        path: &str,
        settings: &Value,
        _: &str,
        generation: &Value,
    ) -> Result<Self::Prepared> {
        note(format!("validate {path}"));
        if settings["threshold"] == 0 {
            return Err(Fault::invalid("invalid threshold"));
        }
        if settings["draft"] == "missing" {
            return Err(Fault::invalid("no such draft"));
        }
        if settings["context"].as_u64() > Some(1000) {
            return Err(Fault::invalid("the plan does not fit"));
        }
        sampling(generation)?;
        Ok((path.into(), settings.clone()))
    }
    fn load((path, settings): Self::Prepared) -> Result<Self> {
        note(format!("load {path}"));
        assert_eq!(LIVE.get(), 0, "previous model must release first");
        if settings["draft"] == "no memory" {
            return Err(Fault::internal("allocation failed"));
        }
        LIVE.set(1);
        Ok(Self(path))
    }
    fn check(&self, r: &Value) -> Result<()> {
        note("check");
        if r["module"]["threshold"] == 0 {
            return Err(Fault::invalid("invalid threshold"));
        }
        sampling(&r["generation"])
    }
    fn run(&mut self, r: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        note("run");
        if ids.is_empty() && r["whole"].is_null() {
            return Err(Fault::invalid("empty prompt"));
        }
        if r["module"]["threshold"] == 0 {
            return Err(Fault::invalid("invalid threshold"));
        }
        for &id in ids {
            emit.token(id, b"ok");
        }
        if r["whole"] == true {
            return Ok(r.clone());
        }
        Ok(r["generation"].clone())
    }
    /// Counts the words, and one more with reasoning.
    fn counter(path: &str, template: &str) -> Result<Counter> {
        if path == "unreadable.gguf" || template.is_empty() {
            return Err(Fault::invalid("no tokenizer"));
        }
        Ok(Box::new(|r| {
            let words = r["prompt"]
                .as_str()
                .ok_or_else(|| Fault::invalid("Supply a prompt"))?;
            let thinks = r["generation"]["enable_thinking"] == true;
            Ok(words.split(' ').count() + usize::from(thinks))
        }))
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
        seeds: Box::new(|| panic!("no seed is drawn here")),
    }
}
/// The engine draws 1, 2, 3 and so on. The cell counts the draws.
fn counted() -> (Engine, Rc<Cell<u64>>) {
    let drawn = Rc::new(Cell::new(0));
    let mut e = engine();
    let count = drawn.clone();
    e.seeds = Box::new(move || {
        count.set(count.get() + 1);
        count.get()
    });
    (e, drawn)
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
fn a_counter_works_beside_the_engine_with_the_settings_of_a_request() {
    let mut e = engine();
    let config = e.load("first.gguf", &json!({})).unwrap();
    let source = Source::Fixture(lwie_module_v1);
    let mut counter = super::Counter::connect(&source, &config).unwrap();
    events();
    // On another thread, and also after the model has gone.
    e.eject();
    let count = std::thread::spawn(move || {
        let prompt = json!({"prompt":"a b c"});
        assert_eq!(counter.count(&config, &prompt), Ok(4));
        let plain = json!({"prompt":"a b c","overrides":{"enable_thinking":false}});
        assert_eq!(counter.count(&config, &plain), Ok(3));
        let wrong = json!({"prompt":"a","overrides":{"temperature":"hot"}});
        assert!(counter.count(&config, &wrong).is_err());
        assert!(counter.count(&config, &json!({})).is_err());
        let mut other = config.clone();
        other["library"] = json!("");
        assert!(counter.serves(&other));
        other["path"] = json!("second.gguf");
        assert!(!counter.serves(&other));
        other["path"] = json!("unreadable.gguf");
        super::Counter::connect(&Source::Fixture(lwie_module_v1), &other).err()
    });
    assert_eq!(count.join().unwrap(), Some(Fault::invalid("no tokenizer")));
    assert_eq!(events(), ["close first.gguf"]);
}

#[test]
fn a_rejected_replacement_keeps_the_resident() {
    let mut e = engine();
    e.load("first.gguf", &json!({})).unwrap();
    assert_eq!(events(), ["validate first.gguf", "load first.gguf"]);
    for (changes, needle) in [
        (json!({"draft":"missing"}), "no such draft"),
        (json!({"context":2000}), "does not fit"),
        (json!({"repeat_penalty":1.5}), "refused sampling"),
    ] {
        let error = e.load("second.gguf", &changes).unwrap_err();
        assert!(error.message.contains(needle), "{error}");
        assert_eq!(error.kind, FaultKind::Invalid, "{error}");
        assert_eq!(events(), ["validate second.gguf"]);
        assert_eq!(e.info().unwrap()["path"], "first.gguf");
        assert!(e.run(&json!({}), &[1], &mut |_, _| true).is_ok());
        events();
    }
    e.load("second.gguf", &json!({})).unwrap();
    let replaced = [
        "validate second.gguf",
        "close first.gguf",
        "load second.gguf",
    ];
    assert_eq!(events(), replaced);
    assert_eq!(e.info().unwrap()["path"], "second.gguf");
}

#[test]
fn a_failure_after_the_release_leaves_the_engine_empty() {
    let mut e = engine();
    e.load("first.gguf", &json!({})).unwrap();
    events();
    let changes = json!({"draft":"no memory"});
    let error = e.load("second.gguf", &changes).unwrap_err();
    assert_eq!(error, Fault::internal("allocation failed"));
    let released = [
        "validate second.gguf",
        "close first.gguf",
        "load second.gguf",
    ];
    assert_eq!(events(), released);
    assert!(e.info().is_err());
    e.load("first.gguf", &json!({})).unwrap();
}

#[test]
fn an_inspection_names_the_profile_and_asks_the_module_for_no_check() {
    let e = engine();
    assert_eq!(e.inspect("second.gguf").unwrap()["profile"], "qwen3.5-9b");
    assert!(events().is_empty());
}

#[test]
fn only_a_request_of_the_client_runs() {
    let mut e = engine();
    e.load("a.gguf", &json!({})).unwrap();
    e.set(&json!({"threshold":6})).unwrap();
    e.load("a.gguf", &json!({"threshold":7})).unwrap();
    assert!(e.set(&json!({"threshold":0})).is_err());
    assert!(e.set(&json!({"repeat_penalty":1.5})).is_err());
    assert_eq!(e.info().unwrap()["settings"]["threshold"], 7);
    e.reset().unwrap();
    let mut seen = events();
    assert_eq!(seen.split_off(2), ["check"; 5]);
    e.run(&json!({}), &[1], &mut |_, _| true).unwrap();
    assert_eq!(events(), ["run"]);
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
    let refused = e.set(&json!({"temperature":-2})).unwrap_err();
    assert_eq!(refused.kind, FaultKind::Invalid);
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

#[test]
fn numbers_that_mean_no_choice_become_settings() {
    let mut e = engine();
    e.load("a.gguf", &json!({})).unwrap();
    // A new seed for each request is a choice, and only a generation draws one.
    assert!(e.resolve(&json!({"seed":-1})).unwrap()["settings"]["seed"].is_null());
    let seed = &e.resolve(&json!({"seed":-2})).unwrap()["settings"]["seed"];
    assert_eq!(*seed, json!(u64::MAX - 1));
    for top_k in [-1, 0, 129] {
        assert!(e.resolve(&json!({ "top_k": top_k })).is_err());
    }
    let resident = &mut e.active.as_mut().unwrap().config;
    resident["features"] = json!(["any-top-k"]);
    for (top_k, kept) in [(-1, 0), (0, 0), (129, 129), (1_000_000, 1_000_000)] {
        let found = e.resolve(&json!({ "top_k": top_k })).unwrap();
        assert_eq!(found["settings"]["top_k"], kept);
    }
    assert!(e.resolve(&json!({"top_k":-2})).is_err());
}

#[test]
fn penalties_over_the_whole_text_have_no_window() {
    let mut e = engine();
    e.profiles[0].settings["penalty_last_n"].take();
    // A module with a window needs its size.
    assert!(e.load("a.gguf", &json!({})).is_err());
    let mut manifest = TestModel::describe();
    manifest["features"] = json!(["text-penalties"]);
    let mut profile = e.profiles[0].clone();
    let own = profile.settings.as_object_mut().unwrap();
    own.remove("penalty_last_n");
    let config = configuration(&manifest, &profile).unwrap();
    assert_eq!(config["options"]["presence_penalty"]["minimum"], -2.0);
    let set = |changes: Value| apply(&mut config.clone(), &changes, "request");
    set(json!({"presence_penalty":-2,"frequency_penalty":1.5,"repeat_penalty":0.9,"top_k":128}))
        .unwrap();
    for wrong in [
        json!({"presence_penalty":2.1}),
        json!({"frequency_penalty":-2.1}),
        json!({"repeat_penalty":0}),
        json!({"penalty_last_n":64}),
        json!({"top_k":0}),
    ] {
        assert!(set(wrong.clone()).is_err(), "{wrong}");
    }
}

/// Whether the description of a setting lets a value through, read as a client reads it.
fn described(option: &Value, value: &Value) -> bool {
    let Some(n) = value.as_f64() else {
        return option["nullable"] == true;
    };
    let above = match option["exclusive_minimum"].as_f64() {
        Some(low) => n > low,
        None => n >= option["minimum"].as_f64().unwrap(),
    };
    let whole = option["type"] == "number" || value.is_u64();
    whole && above && n <= option["maximum"].as_f64().unwrap()
}

#[test]
fn every_number_is_accepted_as_described() {
    let mut profile = profiles().remove(0);
    let neutral = json!({"presence_penalty":0,"frequency_penalty":0,"repeat_penalty":1,"top_k":1,"penalty_last_n":0});
    for (features, open) in [
        (json!([]), false),
        (json!(["any-top-k"]), true),
        (json!(["text-penalties"]), true),
        (json!(["any-top-k", "text-penalties"]), false),
    ] {
        let mut manifest = TestModel::describe();
        manifest["features"] = features.clone();
        profile.settings["seed"] = if open { Value::Null } else { json!(0) };
        let mut config = configuration(&manifest, &profile).unwrap();
        apply(&mut config, &neutral, "request").unwrap();
        let mut checked = Vec::new();
        for (name, option) in config["options"].as_object().unwrap() {
            let Some(most) = option["maximum"].as_f64() else {
                continue;
            };
            checked.push(name.as_str());
            let least = option["minimum"].as_f64();
            let least = least.unwrap_or_else(|| option["exclusive_minimum"].as_f64().unwrap());
            let mut tried = vec![json!(0), json!(0.5), Value::Null];
            if option["type"] == "number" {
                let edges = [least, most].map(|n| [n.next_down(), n, n.next_up()]);
                tried.extend(edges.as_flattened().iter().map(|n| json!(n)));
            } else {
                let [low, high] = [least as u64, option["maximum"].as_u64().unwrap()];
                tried.extend([low, low + 1, high - 1, high].map(|n| json!(n)));
                tried.extend(high.checked_add(1).map(|n| json!(n)));
                // For these two a negative number has a meaning.
                if !matches!(name.as_str(), "top_k" | "seed") {
                    tried.push(json!(-1));
                }
            }
            for value in tried {
                let taken = apply(&mut config.clone(), &json!({name:value}), "request");
                let stated = described(option, &value);
                assert_eq!(
                    taken.is_ok(),
                    stated,
                    "{features} {name} {value}: {taken:?}"
                );
            }
        }
        // A new numeric setting is checked too. These have to be among them.
        for required in [
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repeat_penalty",
            "penalty_last_n",
            "seed",
            "max_tokens",
        ] {
            assert!(checked.contains(&required), "{features} {required}");
        }
        let repeat = &config["options"]["repeat_penalty"];
        if features
            .as_array()
            .unwrap()
            .contains(&json!("text-penalties"))
        {
            assert_eq!(repeat["exclusive_minimum"], 0.0);
            assert!(repeat["help"].as_str().unwrap().contains("above 0"));
        } else {
            assert_eq!(repeat["minimum"], 1.0);
        }
    }
}

#[test]
fn a_declared_output_needs_a_module_that_holds_it() {
    for (request, declares) in [
        (json!({}), false),
        (
            json!({"response_format":{"type":"text"},"tool_choice":"auto"}),
            false,
        ),
        (json!({"tool_choice":"none"}), false),
        (json!({"response_format":{"type":"json_object"}}), true),
        (json!({"tool_choice":"required"}), true),
        (
            json!({"tool_choice":{"type":"function","function":{"name":"f"}}}),
            true,
        ),
    ] {
        assert_eq!(declares_output(&request), declares, "{request}");
    }
}

#[test]
fn token_scores_need_a_module_that_gives_them() {
    let mut e = engine();
    e.load("a.gguf", &json!({})).unwrap();
    for asked in [
        json!({"logprobs":true}),
        json!({"lwie_prompt_logprobs":true}),
    ] {
        events();
        let error = e.run(&asked, &[1], &mut |_, _| true).unwrap_err();
        assert_eq!(error.kind, FaultKind::Invalid);
        assert!(error.message.contains("token-scores"), "{}", error.message);
        assert!(events().is_empty(), "the request never reaches the module");
    }
    let silent = json!({"logprobs":false,"lwie_prompt_logprobs":null});
    assert!(e.run(&silent, &[1], &mut |_, _| true).is_ok());
    e.active.as_mut().unwrap().config["features"] = json!(["token-scores"]);
    let asked = json!({"whole":true,"logprobs":true,"top_logprobs":3,"lwie_prompt_logprobs":true});
    let seen = e.run(&asked, &[], &mut |_, _| true).unwrap();
    for key in ["logprobs", "top_logprobs", "lwie_prompt_logprobs"] {
        assert_eq!(seen[key], asked[key]);
    }
}

struct Other(TestModel);
impl Module for Other {
    type Prepared = <TestModel as Module>::Prepared;
    fn describe() -> Value {
        let mut d = TestModel::describe();
        d["id"] = json!("test/alternate");
        d["embeddings"] = json!({"dimensions":2,"pooling":["last"]});
        d
    }
    fn probe(_: &str) -> Result<Value> {
        Ok(json!({"header_sha256":profiles()[1].header_sha256}))
    }
    fn prepare(
        path: &str,
        settings: &Value,
        t: &str,
        generation: &Value,
    ) -> Result<Self::Prepared> {
        TestModel::prepare(path, settings, t, generation)
    }
    fn load(prepared: Self::Prepared) -> Result<Self> {
        TestModel::load(prepared).map(Self)
    }
    fn check(&self, req: &Value) -> Result<()> {
        self.0.check(req)
    }
    fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        self.0.run(req, ids, emit)
    }
    fn embed(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        assert_eq!(req["module"]["threshold"], 4);
        for (index, text) in req["input"].as_array().into_iter().flatten().enumerate() {
            let n = text.as_str().unwrap().len() as f32;
            // The first letter chooses a width other than the declared one.
            let values = [3. * n, 4. * n, 0.];
            let width = match text.as_str().unwrap().as_bytes()[0] {
                b'<' => 1,
                b'>' => 3,
                _ => 2,
            };
            if !emit.vector(index as u32, &values[..width]) {
                return Err(Fault::internal("interrupted"));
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
        Err(Fault::invalid(EMBEDDINGS_UNSUPPORTED))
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
fn an_embedding_of_another_width_never_reaches_the_application() {
    let mut e = engine();
    e.sources.push(Source::Fixture(other));
    e.load("bad.gguf", &json!({})).unwrap();
    for wrong in ["<", ">"] {
        let request = json!({"input":["a", wrong, "bb"],"pooling":"last"});
        let mut seen = vec![];
        let result = e.embed(&request, &[], &mut |index, values| {
            seen.push((index, values.to_vec()));
            true
        });
        let error = result.unwrap_err();
        assert!(error.message.contains("declares 2"), "{wrong}");
        assert_eq!(error.kind, FaultKind::Internal, "{wrong}");
        assert_eq!(seen, [(0, vec![3., 4.])], "{wrong}");
    }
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
        Ok::<_, Fault>((seen["generation"]["seed"].clone(), seen["seeded"].clone()))
    };
    assert_eq!(seen(json!({})), Ok((Value::Null, json!(false))));
    assert_eq!(seen(json!({"seed":0})), Ok((json!(0), json!(true))));
    assert_eq!(seen(json!({"seed":null})), Ok((Value::Null, json!(false))));
    assert_eq!(seen(json!({"seed":-1})), Ok((Value::Null, json!(false))));
    assert_eq!(
        seen(json!({"seed":-2})),
        Ok((json!(u64::MAX - 1), json!(true)))
    );
    assert!(seen(json!({"seed":0.5})).is_err());
    e.set(&json!({"seed":7})).unwrap();
    assert_eq!(e.info().unwrap()["settings"]["seed"], 7);
    // A profile with a seed keeps it.
    let info = e.load("second.gguf", &json!({})).unwrap();
    assert_eq!(info["settings"]["seed"], 0);
}

/// The seed that the module gets, the `seeded` beside it and the one that `run` reports.
fn generate(e: &mut Engine, overrides: Value) -> [Value; 3] {
    let request = json!({"whole":true,"overrides":overrides});
    let seen = e.run(&request, &[], &mut |_, _| true).unwrap();
    [&seen["generation"]["seed"], &seen["seeded"], &seen["seed"]].map(Value::clone)
}

#[test]
fn a_new_seed_is_drawn_once_for_each_generation() {
    let fresh = |n: u64| [json!(n), json!(false), json!(n)];
    for load in [json!({"seed":-1}), json!({"seed":null})] {
        // The profile has the seed 0.
        let (mut e, drawn) = counted();
        let info = e.load("a.gguf", &load).unwrap();
        assert!(info["settings"]["seed"].is_null());
        assert_eq!(info["sources"]["seed"], "load");
        assert_eq!(generate(&mut e, json!({})), fresh(1));
        assert_eq!(generate(&mut e, json!({"top_k":3})), fresh(2));
        // A fixed seed for one request, and the choice of the load is back.
        let fixed = [json!(9), json!(true), Value::Null];
        assert_eq!(generate(&mut e, json!({"seed":9})), fixed);
        assert_eq!(generate(&mut e, json!({})), fresh(3));
        // A fixed seed for the session, and `reset` returns to the choice of the load.
        e.set(&json!({"seed":7})).unwrap();
        assert_eq!(generate(&mut e, json!({}))[0], 7);
        assert_eq!(drawn.get(), 3);
        assert!(e.reset().unwrap()["settings"]["seed"].is_null());
        assert_eq!(generate(&mut e, json!({})), fresh(4));
    }
    let (mut e, drawn) = counted();
    e.load("a.gguf", &json!({})).unwrap();
    // The seed of the profile repeats.
    let own = [json!(0), json!(false), Value::Null];
    assert_eq!(generate(&mut e, json!({})), own);
    assert_eq!(generate(&mut e, json!({"seed":-1})), fresh(1));
    assert_eq!(generate(&mut e, json!({"seed":-1})), fresh(2));
    assert_eq!(generate(&mut e, json!({})), own);
    e.set(&json!({"seed":-1})).unwrap();
    assert_eq!(generate(&mut e, json!({})), fresh(3));
    assert_eq!(generate(&mut e, json!({})), fresh(4));
    e.reset().unwrap();
    assert_eq!(generate(&mut e, json!({})), own);
    assert_eq!(drawn.get(), 4);
}

#[test]
fn a_check_or_a_question_draws_no_seed() {
    let (mut e, drawn) = counted();
    e.load("a.gguf", &json!({"seed":-1})).unwrap();
    e.set(&json!({"top_k":3})).unwrap();
    assert!(e.set(&json!({"seed":-1,"threshold":0})).is_err());
    assert!(e.set(&json!({"seed":-1,"top_p":2})).is_err());
    assert!(e.resolve(&json!({"seed":-1})).unwrap()["settings"]["seed"].is_null());
    assert!(e.load("a.gguf", &json!({"seed":-1})).unwrap()["reused"] == true);
    assert!(e
        .load("second.gguf", &json!({"seed":-1,"draft":"missing"}))
        .is_err());
    e.info().unwrap();
    e.reset().unwrap();
    assert_eq!(drawn.get(), 0);
    // A profile without a seed leaves the draw to the module.
    e.profiles[0].settings["seed"] = Value::Null;
    e.eject();
    e.load("a.gguf", &json!({"seed":-1})).unwrap();
    let open = [Value::Null, json!(false), Value::Null];
    assert_eq!(generate(&mut e, json!({})), open);
    assert_eq!(generate(&mut e, json!({"seed":-1})), open);
    assert_eq!(drawn.get(), 0);
}

#[test]
fn a_drawn_seed_survives_a_client_that_keeps_doubles() {
    assert!((0..100).all(|_| fresh_seed() >> 53 == 0));
}

#[test]
fn the_qwen4_profile_holds_the_launch_settings() {
    let profile = profiles()
        .into_iter()
        .find(|bundled| bundled.id == "qwen4-35b-a3b")
        .unwrap();
    let manifest = json!({"id":"apple-m5-pro/qwen4","features":["any-top-k","text-penalties"],"options":{"context":{"scope":"load","default":131072}}});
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

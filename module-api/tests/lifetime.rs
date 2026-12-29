use lwie_module_api::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);

/// Counts what a module holds between `validate` and `load`.
static PREPARED: AtomicUsize = AtomicUsize::new(0);

struct Candidate(String);
impl Drop for Candidate {
    fn drop(&mut self) {
        PREPARED.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Fixture;
impl Drop for Fixture {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Module for Fixture {
    type Prepared = Candidate;
    fn describe() -> Value {
        json!({"hardware":"test"})
    }
    fn probe(_: &str) -> Result<Value> {
        Ok(json!({"architecture":"test"}))
    }
    fn prepare(path: &str, settings: &Value, _: &str, generation: &Value) -> Result<Candidate> {
        if settings["bad"] == true || generation["bad"] == true {
            return Err(Fault::invalid("refused"));
        }
        PREPARED.fetch_add(1, Ordering::SeqCst);
        Ok(Candidate(path.into()))
    }
    fn load(prepared: Candidate) -> Result<Self> {
        if prepared.0 == "broken" {
            return Err(Fault::internal("no memory"));
        }
        LIVE.fetch_add(1, Ordering::SeqCst);
        Ok(Self)
    }
    fn check(&self, request: &Value) -> Result<()> {
        if request["generation"]["bad"] == true {
            return Err(Fault::invalid("refused"));
        }
        Ok(())
    }
    fn run(&mut self, _: &Value, ids: &[u32], emit: &mut Emit) -> Result<Value> {
        for &id in ids {
            if !emit.token(id, b"x") {
                return Err(Fault::internal("interrupted"));
            }
        }
        Ok(json!({"count":ids.len()}))
    }
    fn counter(path: &str, _: &str) -> Result<Counter> {
        let held = Self::prepare(path, &Value::Null, "", &Value::Null)?;
        Ok(Box::new(move |request| {
            Ok(held.0.len()
                + request["prompt"]
                    .as_str()
                    .ok_or_else(|| Fault::invalid("no prompt"))?
                    .len())
        }))
    }
}
export_module!(Fixture);

#[test]
fn the_module_owns_and_releases_the_instance_and_the_caller_can_cancel() {
    // SAFETY: this test links the entry point exported by Fixture.
    let mut m = unsafe { Instance::new(lwie_module_v1) };
    assert_eq!(
        m.control(&json!({"op":"describe"})).unwrap()["hardware"],
        "test"
    );
    assert!(m.control(&json!({"op":"run"})).is_err());
    assert!(m.control(&json!({"op":"check"})).is_err());
    let load = json!({"op":"load"});
    let validate = |path| json!({"op":"validate","path":path,"template":"t"});
    // A load takes what the last validation left, once.
    assert!(m.control(&load).is_err());
    for settings in ["settings", "generation"] {
        let mut wrong = validate("synthetic");
        wrong[settings] = json!({"bad":true});
        m.control(&validate("synthetic")).unwrap();
        assert_eq!(m.control(&wrong), Err(Fault::invalid("refused")));
        assert!(m.control(&load).is_err());
    }
    m.control(&validate("broken")).unwrap();
    assert_eq!(m.control(&load), Err(Fault::internal("no memory")));
    assert!(m.control(&load).is_err());
    m.control(&validate("synthetic")).unwrap();
    m.control(&validate("synthetic")).unwrap();
    assert_eq!(PREPARED.load(Ordering::SeqCst), 1);
    assert!(m.control(&json!({"op":"run"})).is_err());
    m.control(&load).unwrap();
    assert_eq!(PREPARED.load(Ordering::SeqCst), 0);
    // Neither replaces a loaded model.
    assert!(m.control(&load).is_err());
    assert!(m.control(&validate("synthetic")).is_err());
    m.control(&json!({"op":"check"})).unwrap();
    assert!(m
        .control(&json!({"op":"check","generation":{"bad":true}}))
        .is_err());
    assert_eq!(LIVE.load(Ordering::SeqCst), 1);
    let mut result = vec![];
    m.call(&json!({"op":"run"}), &[3, 4], &mut |id, bytes| {
        result.push((id, bytes.to_owned()));
        true
    })
    .unwrap();
    assert_eq!(result, [(3, b"x".to_vec()), (4, b"x".to_vec())]);
    assert!(m
        .call(&json!({"op":"run"}), &[3, 4], &mut |_, _| false)
        .is_err());
    assert_eq!(
        m.control(&json!({"op":"embed","input":["text"]})),
        Err(Fault::invalid(EMBEDDINGS_UNSUPPORTED))
    );
    m.control(&json!({"op":"close"})).unwrap();
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    m.control(&validate("synthetic")).unwrap();
    m.control(&load).unwrap();
    drop(m);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    // SAFETY: as above.
    let mut m = unsafe { Instance::new(lwie_module_v1) };
    m.control(&validate("synthetic")).unwrap();
    drop(m);
    assert_eq!(PREPARED.load(Ordering::SeqCst), 0);
    // A counter holds no model, and a handle holds one or the other.
    // SAFETY: as above.
    let mut m = unsafe { Instance::new(lwie_module_v1) };
    let count = json!({"op":"count","prompt":"four"});
    let counter = json!({"op":"counter","path":"abc","template":"t"});
    assert!(m.control(&count).is_err());
    m.control(&counter).unwrap();
    assert_eq!(m.control(&count).unwrap(), json!({"prompt_tokens":7}));
    assert_eq!(
        m.control(&json!({"op":"count"})),
        Err(Fault::invalid("no prompt"))
    );
    assert!(m.control(&load).is_err());
    assert_eq!(PREPARED.load(Ordering::SeqCst), 0);
    m.control(&counter).unwrap();
    assert!(m.control(&json!({"op":"run"})).is_err());
    drop(m);
    assert_eq!(PREPARED.load(Ordering::SeqCst), 0);
    // SAFETY: as above.
    let mut m = unsafe { Instance::new(lwie_module_v1) };
    m.control(&validate("synthetic")).unwrap();
    m.control(&load).unwrap();
    assert!(m.control(&counter).is_err());
    assert!(m.control(&count).is_err());
}

use lwie_module_api::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};

static LIVE: AtomicUsize = AtomicUsize::new(0);

struct Fixture;
impl Drop for Fixture {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Module for Fixture {
    fn describe() -> Value {
        json!({"hardware":"test"})
    }
    fn probe(_: &str) -> Result<Value> {
        Ok(json!({"architecture":"test"}))
    }
    fn load(_: &str, _: &Value) -> Result<Self> {
        LIVE.fetch_add(1, Ordering::SeqCst);
        Ok(Self)
    }
    fn run(&mut self, _: &Value, ids: &[u32], emit: &mut Emit) -> Result<Value> {
        for &id in ids {
            if !emit.token(id, b"x") {
                return Err("interrupted".into());
            }
        }
        Ok(json!({"count":ids.len()}))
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
    let load = json!({"op":"load","path":"synthetic","settings":{}});
    m.control(&load).unwrap();
    assert!(m.control(&load).is_err());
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
        Err(EMBEDDINGS_UNSUPPORTED.to_owned())
    );
    m.control(&json!({"op":"close"})).unwrap();
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    m.control(&load).unwrap();
    drop(m);
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
}

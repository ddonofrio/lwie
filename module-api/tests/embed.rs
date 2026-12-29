use lwie_module_api::*;
use serde_json::{json, Value};

struct Fixture;
impl Module for Fixture {
    type Prepared = ();
    fn describe() -> Value {
        json!({"hardware":"test","embeddings":{"dimensions":2,"pooling":["last"]}})
    }
    fn probe(_: &str) -> Result<Value> {
        Ok(json!({}))
    }
    fn prepare(_: &str, _: &Value, _: &str, _: &Value) -> Result<()> {
        Ok(())
    }
    fn load(_: ()) -> Result<Self> {
        Ok(Self)
    }
    fn check(&self, _: &Value) -> Result<()> {
        Ok(())
    }
    fn run(&mut self, _: &Value, _: &[u32], _: &mut Emit) -> Result<Value> {
        Ok(Value::Null)
    }
    fn embed(&mut self, request: &Value, ids: &[u32], emit: &mut Emit) -> Result<Value> {
        let mut start = 0;
        for (index, n) in request["lengths"].as_array().unwrap().iter().enumerate() {
            let end = start + n.as_u64().unwrap() as usize;
            let sum: u32 = ids[start..end].iter().sum();
            if !emit.vector(index as u32, &[sum as f32, -0.5]) {
                return Err(Fault::internal("interrupted"));
            }
            start = end;
        }
        Ok(json!({"prompt_tokens":ids.len()}))
    }
}
export_module!(Fixture);

#[test]
fn each_input_returns_exact_values_in_order_and_the_caller_can_cancel() {
    // SAFETY: this test links the entry point exported by Fixture.
    let mut m = unsafe { Instance::new(lwie_module_v1) };
    let request = json!({"op":"embed","lengths":[2,1]});
    assert!(m.control(&request).is_err());
    m.control(&json!({"op":"validate","path":"synthetic","template":"t"}))
        .unwrap();
    m.control(&json!({"op":"load"})).unwrap();
    let mut seen = vec![];
    let stats = m
        .call(&request, &[3, 4, 9], &mut |index, bytes| {
            seen.push((index, vector(bytes).unwrap()));
            true
        })
        .unwrap();
    assert_eq!(seen, [(0, vec![7.0, -0.5]), (1, vec![9.0, -0.5])]);
    assert_eq!(stats["prompt_tokens"], 3);
    assert!(m.call(&request, &[3, 4, 9], &mut |_, _| false).is_err());
    assert!(vector(&[0; 3]).is_err() && vector(&[]).is_err());
}

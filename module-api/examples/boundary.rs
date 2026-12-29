//! Measure just the V1 call, its control record and 1,024 callbacks.
use lwie_module_api::*;
use serde_json::{json, Value};
use std::hint::black_box;
use std::time::Instant;

#[test]
fn the_arms_return_the_same_stream() {
    let (a, b) = checksums().unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 1024);
    assert_eq!(a[1023], (1023, b'x'));
}

#[inline(never)]
fn produce(request: &Value, ids: &[u32], emit: &mut Output<'_>) -> Result<Value> {
    let count = request["generation"]["max_tokens"].as_u64().unwrap() as usize;
    for id in &ids[..count] {
        if !emit(*id, b"x") {
            return Err(Fault::internal("Stopped"));
        }
    }
    Ok(json!({"completion_tokens":count,"prompt_tokens":ids.len(),"finish_reason":"length"}))
}

struct Fixture;
impl Module for Fixture {
    type Prepared = ();
    fn describe() -> Value {
        json!({})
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
    fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        produce(req, ids, &mut |id, token| emit.token(id, token))
    }
}
export_module!(Fixture);

struct Experiment {
    module: Instance,
    request: Value,
    ids: Vec<u32>,
}
impl Experiment {
    fn new() -> Result<Self> {
        // SAFETY: the example's fixture entry lives until process exit.
        let mut module = unsafe { Instance::new(black_box(lwie_module_v1)) };
        module.control(&json!({"op":"validate","path":"synthetic","template":"qwen35"}))?;
        module.control(&json!({"op":"load"}))?;
        let request = json!({"op":"run","template":"qwen35","module":{"prefill":"fp16","context":102400},
            "generation":{"temperature":0.0,"top_p":0.95,"top_k":20,"max_tokens":1024}});
        Ok(Self {
            module,
            request,
            ids: (0..100_000).collect(),
        })
    }
    fn call(&mut self, abi: bool, emit: &mut Output<'_>) -> Result<Value> {
        if abi {
            self.module.call(&self.request, &self.ids, emit)
        } else {
            produce(&self.request, &self.ids, emit)
        }
    }
    fn measure(&mut self, abi: bool, iterations: u32) -> Result<f64> {
        let mut sum = 0u64;
        let mut sink = |id: u32, data: &[u8]| {
            sum += u64::from(black_box(id)) + u64::from(black_box(data[0]));
            true
        };
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(self.call(abi, &mut sink)?);
        }
        let nanos = start.elapsed().as_nanos();
        black_box(sum);
        Ok(nanos as f64 / iterations as f64)
    }
}
type Tokens = Vec<(u32, u8)>;
fn checksums() -> Result<(Tokens, Tokens)> {
    let mut test = Experiment::new()?;
    let mut run = |abi| {
        let mut v = vec![];
        test.call(abi, &mut |id, bytes| {
            v.push((id, bytes[0]));
            true
        })?;
        Ok::<_, Fault>(v)
    };
    Ok((run(false)?, run(true)?))
}
fn main() -> Result<()> {
    let (a, b) = checksums()?;
    assert_eq!(a, b);
    let mut test = Experiment::new()?;
    test.measure(false, 100)?;
    test.measure(true, 100)?;
    println!("block,direct_ns,abi_ns,delta_ns");
    for i in 0..32 {
        let mut totals = [0.; 2];
        for b in [false, true, true, false] {
            let arm = b ^ (i % 2 != 0);
            totals[arm as usize] += test.measure(arm, 500)? / 2.;
        }
        println!(
            "{i},{:.2},{:.2},{:.2}",
            totals[0],
            totals[1],
            totals[1] - totals[0]
        );
    }
    Ok(())
}

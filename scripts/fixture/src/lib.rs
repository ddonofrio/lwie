//! Explicit test library. The production library scanner only matches lwie_module_*.
use lwie_module_api::{Emit, Module, Result};
use serde_json::{json, Value};

struct Fixture;
impl Module for Fixture {
    fn describe() -> Value {
        #[cfg(target_os = "macos")]
        let hardware = String::from_utf8(
            std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned();
        #[cfg(not(target_os = "macos"))]
        let hardware = std::env::consts::ARCH;
        json!({"hardware":hardware,"id":"test","architecture":"fixture","version":"0.0.1",
        "options":{"context":{"scope":"load","default":256,"help":"Fixture capacity"},"interval":{"scope":"session","default":4,"help":"Step interval"}}})
    }
    fn probe(path: &str) -> Result<Value> {
        match std::fs::read(path).as_deref() {
            Ok(b"first") => Ok(json!({"header_sha256":"first","quantization":"test"})),
            Ok(b"second") => Ok(json!({"header_sha256":"second","quantization":"test"})),
            _ => Err("Select a test fixture".into()),
        }
    }
    fn load(_: &str, _: &Value) -> Result<Self> {
        Ok(Self)
    }
    fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        if req["validate"] == true {
            return Ok(json!({}));
        }
        let mut count = 0;
        let mut reason = "stop";
        let pieces: [&[u8]; 4] = [b"Hi ", &[0xc3], &[0xa9], b"!"];
        for i in 0..if req["prompt"] == "slow" { 1000 } else { 4 } {
            if req["prompt"] == "slow" {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
            count += 1;
            if !emit.token(i, pieces[i as usize % 4]) {
                reason = "cancelled";
                break;
            }
            if count == req["generation"]["max_tokens"].as_u64().unwrap() {
                reason = "length";
                break;
            }
        }
        Ok(
            json!({"finish_reason":reason,"prompt_tokens":ids.len().max(1),"completion_tokens":count}),
        )
    }
}
lwie_module_api::export_module!(Fixture);

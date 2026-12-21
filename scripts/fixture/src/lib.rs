//! Explicit test library. The production library scanner only matches lwie_module_*.
use lwie_module_api::{output_budget, Emit, Module, Result};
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
        let context = req["module"]["context"].as_u64().unwrap() as usize;
        let requested = req["generation"]["max_tokens"].as_u64().unwrap() as usize;
        let max = output_budget(context, ids.len().max(1), requested)?;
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
            if count == max {
                reason = "length";
                break;
            }
        }
        let mut result = json!({"finish_reason":reason,"prompt_tokens":ids.len().max(1),"completion_tokens":count});
        // With tools, report one call per declared tool, as a module that
        // parsed its own output would. A query of "broken" returns an
        // incomplete call as text instead.
        if let Some(tools) = req["tools"].as_array() {
            let query = req["messages"]
                .as_array()
                .and_then(|m| m.last())
                .map(|m| &m["content"]);
            if query == Some(&json!("broken")) {
                result["tool_calls"] = json!([]);
                result["unparsed_text"] = json!("<tool_call>\n<function=");
            } else {
                result["tool_calls"] = json!(tools
                    .iter()
                    .map(
                        |t| json!({"name":t["function"]["name"],"arguments":{"path":"a.txt","n":2}})
                    )
                    .collect::<Vec<_>>());
                result["unparsed_text"] = json!("");
            }
        }
        Ok(result)
    }
}
lwie_module_api::export_module!(Fixture);

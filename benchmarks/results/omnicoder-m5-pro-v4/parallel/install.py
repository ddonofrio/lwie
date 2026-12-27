"""Install the parallel driver with LWIE's joint speculative loop into an isolated copy.

The driver of the earlier studies verifies the drafts of one request at a time when MTP is on. This one
runs `speculate_from_inner`, the engine's own loop, which puts every live request in the same pass. The
engine's loop changes in one respect: it hands over the tokens of each pass when the pass ends, so the
client can time them.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "omnicoder-m5-pro-v3/parallel"
spec = importlib.util.spec_from_file_location("second_install", BASE / "install.py")
second = importlib.util.module_from_spec(spec)
spec.loader.exec_module(second)
change = second.change

LOOP = [
    ("    max: &[usize], eos: u32, mut head: Option<&mut Head>, defer: bool, journal: &mut Option<Journal>,\n",
     "    max: &[usize], eos: u32, mut head: Option<&mut Head>, defer: bool, journal: &mut Option<Journal>,\n"
     "    emit: &mut dyn FnMut(usize, &[u32]) -> io::Result<()>,\n"),
    ("    let result = speculate_from_inner(model, prompts, firsts, at, max, eos, head, defer, &mut journal);\n",
     "    let result = speculate_from_inner(model, prompts, firsts, at, max, eos, head, defer, &mut journal, &mut |_, _| Ok(()));\n"),
    ("            outputs[s].extend(emitted);\n",
     "            emit(s, &emitted)?;\n            outputs[s].extend(emitted);\n"),
]
EMITTING = """
/// `speculate_from` that hands over each request's tokens when their pass ends.
pub fn speculate_emitting(model: &mut NativeModel, prompts: &[&[u32]], firsts: &[u32], max: &[usize], eos: u32,
    head: Option<&mut Head>, emit: &mut dyn FnMut(usize, &[u32]) -> io::Result<()>) -> io::Result<SpeculativeJoint>
{
    let at = vec![(Duration::ZERO, Instant::now()); prompts.len()];
    let mut journal = None;
    let result = speculate_from_inner(model, prompts, firsts, &at, max, eos, head, false, &mut journal, emit);
    if !model.poisoned { model.drain_journal(&mut journal)?; }
    result
}
"""
DRIVER = [
    ("use compute::native_model::mtp::{fixed::Round, prefill_with_head_as, PrefillHead};",
     "use compute::native_model::{mtp::{prefill_with_head_as, PrefillHead}, sequences::speculate_emitting};"),
    ("            if let Some(round) = rounds.get(i) {\n"
     '                lane["mtp_steps"] = Value::Array(round.steps.iter().map(|s| json!({\n'
     '                    "depth":s.proposed, "proposed":s.proposed, "accepted":s.accepted,\n'
     '                    "rejected":s.proposed-s.accepted, "bonus":s.bonus, "fallback":s.fallback,\n'
     '                    "draft_ns":s.draft_ns, "verify_ns":s.verify_ns,\n'
     "                })).collect());\n"
     "            }\n",
     "            if let Some(run) = &joint {\n"
     "                // The rows of a lane in each pass: its last token and its drafts.\n"
     '                lane["mtp_steps"] = json!([]);\n'
     '                lane["joint"] = json!({"passes_by_rows":run.rows[i],"head":run.head[i],"lookup":run.lookup[i]});\n'
     "            }\n"),
]
CLIENT = [
    ('        request["mtp_steps"] = steps.clone();\n',
     '        request["mtp_steps"] = steps.clone();\n        request["joint"] = stats["joint"].clone();\n'),
    ('"draft_depth":if mtp {4} else {0}', '"draft_depth":if mtp {json!("adaptive")} else {json!(0)}'),
    ('(_, true) => "interleaved-fixed-verifications"', '(_, true) => "joint-adaptive-pass"'),
]


def install(root):
    second.install(root)
    root = root.resolve()
    module = root / "modules/apple-m5-pro/qwen3.5"
    loop = module / "compute/src/sequences.rs"
    change(loop, LOOP)
    mark = "/// The draft vocabulary of sequence `s`: with"
    change(loop, [(mark, EMITTING.lstrip("\n") + "\n" + mark)])
    driver = module / "plugin/src/parallel.rs"
    text = driver.read_text()
    begin = text.index("        let mut rounds = Vec::new();\n")
    end = text.index("        } else {\n            for _ in 1..budget {", begin)
    change(driver, [(text[begin:end],
        "        let mut joint = None;\n"
        "        if let Some(head) = &mut self.head {\n"
        "            joint = Some(speculate_emitting(&mut self.model, &inputs, &next, &vec![budget; count],\n"
        "                bpe.eos(), Some(head), &mut |lane, ids| ids.iter().try_for_each(|&id| deliver(lane, id)))?);\n"),
        *DRIVER])
    client = root / "sdk/examples/benchmark.rs"
    change(client, CLIENT)
    for path in (loop, driver, client):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root))


if __name__ == "__main__":
    install(Path(sys.argv[1]))

"""Install the benchmark driver of several requests into an isolated copy of the measured revision.

The engine stays as it is, with two changes that no result depends on: a session of several sequences can be
planned from outside its crate, and the joint loop with MTP hands over the tokens of each pass when the pass
ends, so that the client can time them. The driver and the client are those of the first study, changed below.
"""

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "omnicoder-m5-pro-v2/parallel"
spec = importlib.util.spec_from_file_location("published_install", BASE / "install.py")
published = importlib.util.module_from_spec(spec)
spec.loader.exec_module(published)
change = published.change

PLANNED = [("    fn with_sequences(mut reader: R, file_len: u64, capacity: usize, sequences: usize)",
            "    pub fn with_sequences(mut reader: R, file_len: u64, capacity: usize, sequences: usize)")]
LOOP = [
    ("    max: &[usize], eos: u32, mut head: Option<&mut Head>, defer: bool, journal: &mut Option<Journal>,\n",
     "    max: &[usize], eos: u32, mut head: Option<&mut Head>, defer: bool, journal: &mut Option<Journal>,\n"
     "    emit: &mut dyn FnMut(usize, &[u32]) -> io::Result<()>,\n"),
    ("    let result = speculate_from_inner(model, prompts, firsts, at, max, eos, head, defer, &mut journal);\n",
     "    let result = speculate_from_inner(model, prompts, firsts, at, max, eos, head, defer, &mut journal, &mut |_, _| Ok(()));\n"),
    ("            outputs[s].extend(emitted);\n",
     "            emit(s, &emitted)?;\n            outputs[s].extend(emitted);\n"),
]
EMITTING = """/// `speculate_from` that hands over each request's tokens when their pass ends.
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
SETTINGS = [
    ("    context: usize,\n", "    sequences: usize,\n    context: usize,\n"),
    ("const NUMBERS: [(&str, Domain); 3] = [\n",
     'const NUMBERS: [(&str, Domain); 4] = [\n    ("sequences", Domain::new(Range::Whole(1, 8))),\n'),
    ('        "context":{"default":102400,',
     '        "sequences":{"default":1,"scope":"load","help":"Independent resident prompts"},\n'
     '        "context":{"default":102400,'),
]
METAL = [
    ("use super::{\n    delivery::Delivery,",
     '#[path = "parallel.rs"]\nmod parallel;\nuse super::{\n    delivery::Delivery,'),
    ("Planned::new(reader, len, settings.context)?;",
     "Planned::with_sequences(reader, len, settings.context, settings.sequences)?;"),
    ("NativeModel::load_planned(model)?;",
     "NativeModel::load_planned(model)?;\n"
     "        for sequence in 1..s.sequences {\n            model.reset_sequence(sequence)?;\n        }\n"
     "        if s.sequences > 1 {\n            model.enable_speculation()?;\n        }"),
    # One budget check covers one prompt. The driver checks every lane.
    ("        let max = output_budget(self.model.capacity(), input.len(), max)?;\n", ""),
]
DRIVER = [
    ("use super::{bad, native_phase_clock, qwen35, Emit, State};",
     "use super::{native_phase_clock, qwen35, Emit, State};"),
    ("fn split(ids: &[u32], width: usize, cap: usize, budget: usize)",
     "fn bad(message: &str) -> io::Error {\n    io::Error::new(io::ErrorKind::InvalidInput, message)\n}\n\n"
     "fn split(ids: &[u32], width: usize, cap: usize, budget: usize)"),
    ("let bpe = &self.bpe;", "let bpe = &self.text.bpe;"),
    ("let specials = &self.specials;", "let specials = &self.text.specials;"),
    ("use compute::native_model::mtp::{fixed::Round, prefill_with_head_as, PrefillHead};",
     "use compute::native_model::{mtp::{prefill_with_head_as, PrefillHead}, sequences::speculate_emitting};"),
    ("        let reset_ns = if self.used {",
     "        // This driver runs every prompt whole. It keeps and takes no prefix copy.\n"
     "        self.model.set_prefix_snapshots(0)?;\n"
     "        self.model.select(0)?;\n"
     "        let reset_ns = if self.model.position() != 0 {"),
    ("        self.used = true;\n", ""),
    ("            if let Some(round) = rounds.get(i) {\n"
     '                lane["mtp_steps"] = Value::Array(round.steps.iter().map(|s| json!({\n'
     '                    "depth":s.proposed, "proposed":s.proposed, "accepted":s.accepted,\n'
     '                    "rejected":s.proposed-s.accepted, "bonus":s.bonus, "fallback":s.fallback,\n'
     '                    "draft_ns":s.draft_ns, "verify_ns":s.verify_ns,\n'
     "                })).collect());\n"
     "            }\n",
     '            lane["joint"] = json!({"matrix":self.model.matrix_products()});\n'
     "            if let Some(run) = &joint {\n"
     "                // The rows of a lane in each pass: its last token and its drafts.\n"
     '                lane["mtp_steps"] = json!([]);\n'
     '                lane["joint"]["passes_by_rows"] = json!(run.rows[i]);\n'
     '                lane["joint"]["head"] = json!(run.head[i]);\n'
     '                lane["joint"]["lookup"] = json!(run.lookup[i]);\n'
     "            }\n"),
]
ROUNDS = ("        let mut rounds = Vec::new();\n", "        } else {\n            for _ in 1..budget {",
          "        let mut joint = None;\n"
          "        if let Some(head) = &mut self.head {\n"
          "            joint = Some(speculate_emitting(&mut self.model, &inputs, &next, &vec![budget; count],\n"
          "                bpe.eos(), Some(head), &mut |lane, ids| ids.iter().try_for_each(|&id| deliver(lane, id)))?);\n")
CLIENT = [
    ("use lwie::{Engine, Result};\n",
     "use lwie::Engine;\n"),
    ("fn job_shape(job: &Value)",
     "type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;\n\nfn job_shape(job: &Value)"),
    ("    let info = engine.load(", "    engine.load("),
    ("    let load_ns = now() - load;\n",
     "    let load_ns = now() - load;\n"
     "    // Both visits process the whole prompt.\n"
     '    let info = engine.set(&json!({"prefix_snapshots":0}))?;\n'
     '    if !mtp && info["device"]["speculation"]["enabled"] != false {\n'
     '        return Err("Keep the prediction head away from the arm without MTP".into());\n'
     "    }\n"),
    ('!matches!(key.as_str(), "context" | "sequences" | "mtp_head")',
     '!matches!(key.as_str(), "context" | "sequences") && !(mtp && key == "mtp_head")'),
    ('    if mtp {\n        request["mtp_steps"]',
     '    request["joint"] = stats["joint"].clone();\n    if mtp {\n        request["mtp_steps"]'),
    ('"draft_depth":if mtp {4} else {0}', '"draft_depth":if mtp {json!("adaptive")} else {json!(0)}'),
    ('(_, true) => "interleaved-fixed-verifications"', '(_, true) => "joint-adaptive-pass"'),
]


def between(text, start, end, keep=""):
    """The one passage from `start` up to `end`, and `keep` of the end with it."""
    if text.count(start) != 1 or text.index(start) > (stop := text.find(end, text.index(start))):
        raise ValueError(f"Check the pinned source at {start!r}")
    return text[text.index(start):stop + len(keep)]


def install(root):
    root = root.resolve()
    if (root / ".git").exists() or not re.fullmatch(r"[0-9a-f]{40}", root.name):
        raise ValueError("Provide the dedicated git archive extraction directory")
    module = root / "modules/apple-m5-pro/qwen3.5"
    plugin, compute = module / "plugin/src", module / "compute/src"
    client, metal, loop = root / "sdk/examples/benchmark.rs", plugin / "metal.rs", compute / "sequences.rs"
    change(compute / "native_model.rs", PLANNED)
    mark = "/// The draft vocabulary of sequence `s`: with"
    change(loop, [*LOOP, (mark, EMITTING + mark)])
    change(plugin / "lib.rs", SETTINGS)
    tail = between(metal.read_text(), '        let measured = req.get("native_timing")', "        Ok(result)\n    }\n", "        Ok(result)")
    change(metal, [*METAL, (tail,
        '        if params.temperature != 0.0 || req["native_timing"] != true || s.attention != "chunked" {\n'
        '            return Err(Fault::invalid("Use greedy native timing for the parallel driver"));\n'
        "        }\n"
        "        Ok(self.batch(input, max, emit)?)")])
    for name in ("parallel.rs", "check.rs"):
        (plugin / name).write_text((BASE / "native" / name).read_text())
    driver = plugin / "parallel.rs"
    start, end, joint = ROUNDS
    change(driver, [(between(driver.read_text(), start, end), joint), *DRIVER])
    client.write_text((BASE / "sdk/benchmark.rs").read_text())
    change(client, CLIENT)
    for path in (compute / "native_model.rs", loop, client, plugin / "lib.rs", metal, driver, plugin / "check.rs"):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root))


if __name__ == "__main__":
    install(Path(sys.argv[1]))

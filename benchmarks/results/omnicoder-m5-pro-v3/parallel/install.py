"""Install the parallel driver of the v0.0.1 study into an isolated copy of a later version."""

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

# The driver and the client are the published ones except for these lines.
DRIVER = [
    ("        let reset_ns = if self.used {",
     "        // This driver runs every prompt whole. It keeps and takes no prefix copy.\n"
     "        self.model.set_prefix_snapshots(0)?;\n"
     "        self.model.select(0)?;\n"
     "        let reset_ns = if self.model.position() != 0 {"),
    ("        self.used = true;\n", ""),
]
CLIENT = [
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
]


def install(root):
    root = root.resolve()
    if (root / ".git").exists() or not re.fullmatch(r"[0-9a-f]{40}", root.name):
        raise ValueError("Provide the dedicated git archive extraction directory")
    module = root / "modules/apple-m5-pro/qwen3.5"
    plugin = module / "plugin/src"
    fixed = module / "compute/src/fixed_mtp.rs"
    client = root / "sdk/examples/benchmark.rs"
    change(plugin / "lib.rs", [
        ("    context: usize,", "    sequences: usize,\n    context: usize,"),
        ('        "context":{"default":102400,',
         '        "sequences":{"default":1,"minimum":1,"maximum":8,"scope":"load","help":"Independent resident prompts"},\n'
         '        "context":{"default":102400,'),
    ])
    metal = plugin / "metal.rs"
    source = metal.read_text()
    start = '        let measured = req.get("native_timing")'
    finish = "        Ok(result)\n    }\n"
    if source.count(start) != 1 or source.count(finish) != 1:
        raise ValueError("Check the request path of metal.rs")
    tail = source[source.index(start):source.index(finish) + len("        Ok(result)")]
    change(metal, [
        ("use super::{\n    delivery::Delivery,",
         '#[path = "parallel.rs"]\nmod parallel;\nuse super::{\n    delivery::Delivery,'),
        ("NativeModel::load(reader, len, s.context)?;",
         "NativeModel::load_sequences(reader, len, s.context, s.sequences)?;\n"
         "        if s.sequences > 1 {\n            model.enable_speculation()?;\n        }"),
        (tail,
         '        if params.temperature != 0.0 || req["native_timing"] != true || s.attention != "chunked" {\n'
         '            return Err(bad("Use greedy native timing for the parallel driver"));\n'
         "        }\n"
         "        self.batch(input, max, emit)"),
        # One budget check covers one prompt. The driver checks every lane.
        ("        let max = output_budget(self.model.capacity(), input.len(), max).map_err(|e| bad(&e))?;\n", ""),
    ])
    for name, edits in (("parallel.rs", DRIVER), ("check.rs", [])):
        (plugin / name).write_text((BASE / "native" / name).read_text())
        change(plugin / name, edits)
    fixed.write_text(fixed.read_text() + "\n" + (BASE / "native/rounds.rs").read_text())
    client.write_text((BASE / "sdk/benchmark.rs").read_text())
    change(client, CLIENT)
    for path in [client, fixed, plugin / "lib.rs", metal, plugin / "parallel.rs", plugin / "check.rs"]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root))


if __name__ == "__main__":
    install(Path(sys.argv[1]))

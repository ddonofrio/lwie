"""Install the private test driver into an isolated copy of the pinned source."""

import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def change(path, edits):
    text = path.read_text()
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError(f"Check the pinned source for {path.name}: {before!r}")
        text = text.replace(before, after)
    path.write_text(text)


def install(root):
    root = root.resolve()
    if (root / ".git").exists() or root.name != "a8eb13d0255e0100f3be0251149dcc1d5dc3f376":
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
    begin = source.index("        if input.is_empty()")
    end = source.index("        self.model\n            .set_sampling", begin)
    tail = source.index('        let measured = req.get("native_timing")', end)
    finish = source.index("        Ok(result)", tail) + len("        Ok(result)")
    change(metal, [
        ("use super::Settings;", '#[path = "parallel.rs"]\nmod parallel;\nuse super::Settings;'),
        ("NativeModel::load(reader, len, s.context)?;",
         "NativeModel::load_sequences(reader, len, s.context, s.sequences)?;\n"
         "        if s.sequences > 1 { model.enable_speculation()?; }"),
        (source[begin:end],
         '        if params.temperature != 0.0 || req["native_timing"] != true {\n'
         '            return Err(bad("Use greedy native timing for the parallel driver"));\n'
         '        }\n'),
        (source[tail:finish], "        self.batch(input, max, emit)"),
    ])
    for name in ("parallel.rs", "check.rs"):
        shutil.copyfile(HERE / "native" / name, plugin / name)
    fixed.write_text(fixed.read_text() + "\n" + (HERE / "native/rounds.rs").read_text())
    shutil.copyfile(HERE / "sdk/benchmark.rs", client)
    for path in [client, fixed, plugin / "lib.rs", metal, plugin / "parallel.rs", plugin / "check.rs"]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root))


if __name__ == "__main__":
    install(Path(sys.argv[1]))

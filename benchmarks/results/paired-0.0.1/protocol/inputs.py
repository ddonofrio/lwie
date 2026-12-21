"""Build deterministic, shareable workload prefixes from versioned LWIE sources."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from tools.validate import digest, write

REVISION = "7dca923cfb1d4f71e8897e10d3e1e8323409f3c5"


def build(work):
    base = work / REVISION
    code = base / "modules/apple-m5-pro/qwen3.5/compute/src"
    files = sorted(code.rglob("*.rs"))
    corpus = "\n".join(
        "// " + p.relative_to(base).as_posix() + "\n" + p.read_text() for p in files
    )
    texts = [
        corpus,
        (
            "Every whale has an individual rhythm. The crew recorded its movements at sunrise. "
            * 1400
        ),
        (
            "Ada asked about the tides. Pat answered with the next high water time. "
            * 1400
        ),
    ]
    user = "<|im_start|>user\n"
    task = "\n\nCreate a Rust test table for lane {lane}. Print all 512 explicit rows, starting at index zero. Each row is a call to check with the decimal index as its sole argument. Put one call per line in a Rust code block. Expand every row individually.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n```rust\ncheck(0);\ncheck(1);\ncheck(2);\n"
    parts = (
        [dict(text=t, special=False) for t in texts]
        + [dict(text=user, special=True)]
        + [dict(text=task.format(lane=i), special=True) for i in range(1, 9)]
    )
    output = subprocess.check_output(
        [work / "tokenize", work / "model.gguf"], input=json.dumps(parts).encode()
    )
    raw = [json.loads(line) for line in output.splitlines()]
    assert len(raw) == 12
    data = work / "source"
    meta = {
        "source": REVISION,
        "files": [str(f.relative_to(base)) for f in files],
        "user": user,
        "task": task,
        "cases": {},
    }
    for kind, body, text in zip(["code", "prose", "conversation"], raw, texts):
        for length in range(10000, 110001, 10000) if kind == "code" else [10000]:
            for lane in range(
                1, 1 + ({10000: 8, 50000: 2}.get(length, 1) if kind == "code" else 1)
            ):
                start = raw[3]
                suffix = raw[3 + lane]
                size = length - len(start) - len(suffix)
                offset = (lane - 1) * 12000
                tokens = start + body[offset : offset + size] + suffix
                assert len(tokens) == length
                key = f"{kind}-{length}-lane{lane}"
                path = data / "inputs" / (key + ".json")
                write(path, tokens)
                meta["cases"][key] = dict(
                    input_ids=len(tokens),
                    offset=offset,
                    prefix_length=size,
                    source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    tokens=dict(path=str(path.relative_to(data)), sha256=digest(path)),
                )
    write(work / "inputs.json", meta)


if __name__ == "__main__":
    build(Path(sys.argv[1]))

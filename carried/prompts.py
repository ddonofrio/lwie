"""Cut prompts of exact token counts from texts of this repository, with a running server as the counter.
    prompts.py OUT PLAN REPO        needs `benchmarks` of issue 95's tools in PYTHONPATH and Splash at its port
Every length has four texts of its own, two of code and two of prose, so no visit repeats the one before."""
import json
import sys
from pathlib import Path

from tools import splash

LENGTHS = (64, 256, 1024)
TEXTS = {
    "code-a": "modules/apple-m5-pro/qwen3.5/compute/src", "code-b": "modules/apple-m5-pro/qwen4/compute/src/routing",
    "prose-a": "modules", "prose-b": "docs",
}
ASK = "\n\nSay in one sentence what this is about."


def source(repo, name):
    kind = "*.rs" if name.startswith("code") else "*.md"
    files = sorted(path for path in (repo / TEXTS[name]).rglob(kind) if path.stat().st_size > 2000)
    text = "\n".join(path.read_text(encoding="utf-8") for path in files[:12])
    if len(text) < 60_000:
        text += "\n".join(path.read_text(encoding="utf-8") for path in sorted((repo / ".agents").rglob("*.md"))[:12]) if kind == "*.md" else ""
    return text


def main(out, plan, repo):
    model = splash.call("/v1/models")["data"][0]["id"]

    def count(text):
        body = {"model": model, "messages": [{"role": "user", "content": text + ASK}]}
        return splash.call("/v1/chat/completions/count_tokens", body)["input_tokens"]

    prompts = {}
    for name in TEXTS:
        text, start = source(repo, name), 0
        for length in LENGTHS:
            # A piece of its own for each length, from the start of a line.
            piece = text[start:start + 12 * length]
            low, high = 0, len(piece)
            if count(piece) < length:
                raise SystemExit(f"{name} is too short for {length} tokens")
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (middle, high) if count(piece[:middle]) <= length else (low, middle)
            cut = next((at for at in range(low, max(low - 400, 0), -1) if count(piece[:at]) == length), None)
            if cut is None:
                raise SystemExit(f"No cut of {name} gives {length} tokens")
            prompts[f"{name}-{length}"] = piece[:cut] + ASK
            start = text.index("\n", start + cut) + 1
    wanted = {cell.split(":")[1] for stage in json.loads(Path(plan).read_text())["stages"].values() for cell in stage["cells"]}
    assert wanted == set(prompts), wanted ^ set(prompts)
    Path(out).write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(prompts), "prompts")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))

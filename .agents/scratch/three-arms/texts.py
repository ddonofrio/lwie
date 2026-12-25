"""New texts of Rust source, so that no visit reads a text that another visit has read.

An engine reads the n-gram rows of a text from the SSD the first time that it meets them
(issue 201). A text that comes back would hide that wait. Each text takes other files.
"""
import collections
import hashlib
import json
from pathlib import Path

from tools import splash

REGISTRY = Path.home() / ".cargo/registry/src"
GENERATED = ("windows", "libc-", "typenum-")  # Bindings and tables, not what people write
HEAD = "Read this code.\n\n```rust\n"


def sources():
    """The source files of the crates, one version of each, without copies, in the order of their digests."""
    crates = {}
    for folder in sorted(REGISTRY.glob("*/*")):
        if folder.is_dir() and not folder.name.startswith(GENERATED):
            crates[folder.name.rpartition("-")[0]] = folder
    found = {}
    for folder in crates.values():
        for path in folder.rglob("*.rs"):
            text = path.read_text(encoding="utf-8", errors="replace")
            found[hashlib.sha256(text.encode()).hexdigest()] = text
    return [found[digest] for digest in sorted(found)]


def cut(model, code, target):
    """The longest start of `code` whose prompt has `target` tokens, or up to three fewer."""
    def count(size):
        body = {"model": model, "messages": [{"role": "user", "content": HEAD + code[:size] + splash.TASK}]}
        return splash.call("/v1/chat/completions/count_tokens", body)["input_tokens"]

    low, high, size = (0, 0), (len(code), count(len(code))), 0
    if high[1] < target:
        raise SystemExit(f"{len(code)} characters hold {high[1]} tokens, under {target}")
    while high[0] - low[0] > 1 and low[1] != target:
        # Between the ends in proportion, and a bit to one side so that both of them move
        share = (target + 0.5 - low[1]) / max(high[1] - low[1], 1)
        size = min(max(low[0] + int(share * (high[0] - low[0])), low[0] + 1), high[0] - 1)
        now = (size, count(size))
        low, high = (now, high) if now[1] <= target else (low, now)
    if target - low[1] > 3:
        raise SystemExit(f"no cut gives {target} tokens, the nearest {low[1]}")
    return HEAD + code[:low[0]] + splash.TASK


def make(path, wanted):
    """Write `{name: [texts]}` for `{name: (tokens, texts)}`. A server that counts tokens has to run."""
    model, files = splash.call("/v1/models")["data"][0]["id"], collections.deque(sources())
    found = {}
    for name, (tokens, number) in wanted.items():
        found[name] = []
        for _ in range(number):
            code = ""
            while len(code) < 6 * tokens:
                if not files:
                    raise SystemExit("the crates hold too little source for all texts")
                code += files.popleft() + "\n"
            found[name].append(cut(model, code, tokens))
    path.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    print("New texts:", {name: len(own) for name, own in found.items()}, "files left", len(files), flush=True)


class Fresh(dict):
    """Prompts by name. A name with new texts gives another one each time."""

    def __init__(self, prompts, pool):
        super().__init__(prompts)
        self.pool = pool

    def __getitem__(self, name):
        return self.pool[name].pop(0) if name in self.pool else super().__getitem__(name)

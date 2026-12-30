"""New texts of Rust source, so that no visit reads a text that another visit has read.

An engine reads the n-gram rows of a text from the SSD the first time that it meets them
(issue 201). A text that comes back would hide that wait. Each text takes other files.
"""
import bisect
import hashlib
import json
from pathlib import Path

from tools import splash

REGISTRY = Path.home() / ".cargo/registry/src"
GENERATED = ("windows", "libc-", "typenum-", "linux-raw-sys-")  # Bindings and tables, not what people write
OWN = 3000  # Characters that tell a file from every other. A shorter start may be a license that many share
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
        raise ValueError(f"{len(code)} characters hold {high[1]} tokens, under {target}")
    while high[0] - low[0] > 1 and low[1] != target:
        # Between the ends in proportion, and a bit to one side so that both of them move
        share = (target + 0.5 - low[1]) / max(high[1] - low[1], 1)
        size = min(max(low[0] + int(share * (high[0] - low[0])), low[0] + 1), high[0] - 1)
        now = (size, count(size))
        low, high = (now, high) if now[1] <= target else (low, now)
    if target - low[1] > 3:
        raise ValueError(f"no cut gives {target} tokens, the nearest {low[1]}")
    return HEAD + code[:low[0]] + splash.TASK


def unread(texts):
    """The source files after the last one that `texts` took. `make` takes them in the order of `sources`."""
    files, read = sources(), "\n".join(text for group in texts.values() for text in group)
    long = [place for place, file in enumerate(files) if len(file) > OWN]
    # One further than the first that is not there whole: the last text may have ended inside of it
    count = bisect.bisect_left(long, True, key=lambda place: files[place][:OWN] not in read) + 1
    return files[long[count]:] if count < len(long) else []


def make(path, wanted):
    """Bring the texts in `path` to `{name: (tokens, texts)}`, and keep those that it has. A server that counts tokens has to run."""
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    model, rest = splash.call("/v1/models")["data"][0]["id"], (unread(found) if found else sources())[::-1]
    for name, (tokens, number) in wanted.items():
        found.setdefault(name, [])
        for _ in range(number - len(found[name])):
            code = ""
            while len(code) < 6 * tokens and rest:
                code += rest.pop() + "\n"
            text = cut(model, code, tokens)
            rest.append(code[len(text) - len(HEAD) - len(splash.TASK):])  # The next text goes on where this one ends
            found[name].append(text)
    path.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")


class Spent(Exception):
    """Every text of a length has been read."""


class Pool(dict):
    """Prompts by name. A name in `texts` gives the next text each time, from the place that `used` counts."""

    def __init__(self, prompts, texts, used):
        super().__init__(prompts)
        self.texts, self.used = texts, used

    def __getitem__(self, name):
        if name not in self.texts:
            return super().__getitem__(name)
        self.used[name] += 1
        if self.used[name] > len(self.texts[name]):
            raise Spent(f"No new text of {name} is left after {len(self.texts[name])}. A new folder makes new ones")
        return self.texts[name][self.used[name] - 1]

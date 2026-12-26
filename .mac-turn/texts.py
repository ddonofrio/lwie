"""Prompts of 1,000, 4,000, 32,000 and 97,000 tokens for issue 189: texts.py TEXTS-ISSUE-49 LONG.txt OUT

Each ends inside a natural text, which the reply goes on with. The context before its
start is whole other texts. Writes OUT/long.txt (4,000 to 97,000) and OUT/short.txt (1,000)."""
import hashlib, json, sys
from array import array
from pathlib import Path

source, long, out = map(Path, sys.argv[1:4])
texts = {}
for text in json.loads((source / "texts.json").read_text()):
    data = (source / f"{text['name']}.u32").read_bytes()
    assert hashlib.sha256(data).hexdigest() == text["sha256"], text["name"]
    texts[text["name"]] = list(array("I", data))
texts["code-rust"] = [int(token) for token in long.read_text().splitlines()[0].split()]
print({name: len(tokens) for name, tokens in texts.items()})
TAIL = 4000
BEFORE = {"code-rust": [], "code-1": ["code-2", "prose-1", "prose-2", "code-rust"], "prose-1": ["prose-2", "code-2", "code-1", "code-rust"]}


def prompt(name, tokens):
    if name == "code-rust" or tokens <= TAIL:
        found = texts[name][:tokens]
    else:
        found = [token for other in BEFORE[name] for token in texts[other]][: tokens - TAIL] + texts[name][:TAIL]
    assert len(found) == tokens, (name, tokens, len(found))
    return " ".join(map(str, found)) + "\n"


out.mkdir(parents=True, exist_ok=True)
(out / "long.txt").write_text("".join(prompt(name, tokens) for tokens in (4000, 32000, 97000) for name in BEFORE))
(out / "short.txt").write_text("".join(prompt(name, 1000) for name in BEFORE))

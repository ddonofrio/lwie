"""Add the two short texts and long prose to the prompts of a run, the prose from the notes and the journal of this repository.

  PYTHONPATH=REPO/benchmarks python3 prose.py PROMPTS.json OUT.json

OUT.json has the texts of PROMPTS.json with `code`, `prose`, `prose-32k`, `prose-100k` and `prose-129k`. The
number is about how many tokens a text has. The last one leaves room for a reply in 131,072.
Run it from the commit under test in every arm: a new note changes the texts.
"""
import json
import sys
from pathlib import Path

from tools import splash

AGENTS = Path(__file__).resolve().parents[3] / ".agents"
# Characters, at about four for a token.
LENGTHS = {"prose-32k": 128_000, "prose-100k": 400_000, "prose-129k": 460_000}
ASK = "\n\nTell in plain prose, without lists or tables, what these notes say about how the work went and what was learned."


def main(prompts, out):
    texts = json.loads(Path(prompts).read_text())
    notes = "\n\n".join(path.read_text() for path in [*sorted(AGENTS.glob("notes/2*.md")), *sorted(AGENTS.glob("investigations/qwen4-*.md"))])
    if len(notes) < max(LENGTHS.values()):
        raise SystemExit(f"The notes have only {len(notes)} characters")
    texts |= {name: splash.SHORT[name] for name in ("code", "prose")}
    texts |= {name: notes[:length] + ASK for name, length in LENGTHS.items()}
    Path(out).write_text(json.dumps(texts))


if __name__ == "__main__":
    main(*sys.argv[1:])

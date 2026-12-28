"""Add long prose to the prompts of a run, from the notes and the journal of this repository.

  python3 prose.py PROMPTS.json OUT.json

OUT.json has the texts of PROMPTS.json with `prose-32k` and `prose-100k`, about that many tokens.
Run it from the commit under test in every arm: a new note changes the texts.
"""
import json
import sys
from pathlib import Path

AGENTS = Path(__file__).resolve().parents[3] / ".agents"
# Characters, at about four for a token.
LENGTHS = {"prose-32k": 128_000, "prose-100k": 400_000}
ASK = "\n\nTell in plain prose, without lists or tables, what these notes say about how the work went and what was learned."


def main(prompts, out):
    texts = json.loads(Path(prompts).read_text())
    notes = "\n\n".join(path.read_text() for path in [*sorted(AGENTS.glob("notes/2*.md")), *sorted(AGENTS.glob("investigations/qwen4-*.md"))])
    if len(notes) < max(LENGTHS.values()):
        raise SystemExit(f"The notes have only {len(notes)} characters")
    texts |= {name: notes[:length] + ASK for name, length in LENGTHS.items()}
    Path(out).write_text(json.dumps(texts))


if __name__ == "__main__":
    main(*sys.argv[1:])

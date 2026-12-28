"""Issue 144, step 2, on the steady testbed (benchmarks/steady.md): does the block hide beside the draft?

    turn.py build    when nobody measures, 2 minutes
    turn.py run      alone on the Mac, 10 minutes with room for a refused process
    turn.py decide   the table and the answer, by the rule of README.md. `run` ends with it

It works in the worktree that holds it and writes to OUT (~/lwie-block-beside-results).
"""
import array, json, os, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
tree = here.parent
sys.path[:0] = [str(tree / "benchmarks"), str(here)]
import decide

REPO = Path("/Users/diego/code/lwie")
MODEL = Path("/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DRAFT = REPO / ".build/qwen4-drafts-evidence/incoai"
TEXTS = REPO / ".build/qwen4-fidelity-evidence/texts"
OUT = Path(os.environ.get("OUT", Path.home() / "lwie-block-beside-results"))
crate = tree / "modules/apple-m5-pro/qwen4/compute"
program = crate / "target/release/examples/block_beside"
LINES = 4
NEEDED = 1011  # Tokens of a text that the program reads


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "--release", "--locked", "--example", "block_beside"], cwd=crate, check=True)
    lines = []
    for text in json.loads((TEXTS / "texts.json").read_text()):
        tokens = array.array("I", (TEXTS / f"{text['name']}.u32").read_bytes())
        print(text["name"], len(tokens), "tokens", "" if len(tokens) >= NEEDED else "TOO SHORT, left out")
        if len(tokens) >= NEEDED:
            lines.append(" ".join(map(str, tokens)))
    assert len(lines) >= LINES, "the turn needs four long texts"
    (OUT / "sequences.txt").write_text("\n".join(lines) + "\n")
    for path in (MODEL, DRAFT):
        assert path.exists(), path


def run():
    from tools import steady

    commit = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    (OUT / "commit").write_text(commit)
    with steady.Testbed(OUT) as bed:
        for line in range(LINES):
            for label in (f"text-{line}", f"text-{line}-again"):
                bed.before(label)
                with bed.during(label) as own, (OUT / f"{label}.tsv").open("w") as file:
                    code = subprocess.run([program, MODEL, DRAFT, OUT / "sequences.txt", "--line", str(line)], stdout=file).returncode
                verdict = own.verdict()
                print(label, "exit", code, "accepted" if verdict["accepted"] else verdict["reasons"], flush=True)
                if code == 0 and verdict["accepted"]:
                    break
    decide.main(OUT)


{"build": build, "run": run, "decide": lambda: decide.main(OUT)}[sys.argv[1]]()

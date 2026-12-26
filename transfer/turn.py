#!/usr/bin/env python3
"""The steady Mac turn of issue 97: main against the head in two parts, in whole passes.

  turn.py build BASE NEW     both trees at these commits, about 8 min, while nobody measures
  turn.py pass               eight processes, ABBA BAAB, about 20 min with the rests
  turn.py draft              the same for the draft's run, about 12 min
  turn.py table pass|draft   the figures of the accepted runs again

A refused run is kept and run again at the end, twice at most. Nothing is pushed or deleted.
"""
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
REPO = Path("/Users/diego/code/lwie")
TREES = {"base": HOME / "lwie-head-base", "new": HOME / "lwie-head-main"}
OUT = HOME / "lwie-token-selection-results" / "steady"
CRATE = "modules/apple-m5-pro/qwen4/compute"
MODEL = "/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
EVIDENCE = REPO / ".build"
ORDER = "base new new base new base base new".split()
PARTS = {
    "pass": ("verify_pass", [MODEL, "rows", HOME / "lwie-speculation-results/sequences.txt"]),
    "draft": ("draft", ["time", MODEL, EVIDENCE / "qwen4-drafts-evidence/incoai", EVIDENCE / "qwen4-fidelity-evidence/texts",
                        EVIDENCE / "qwen4-fidelity-evidence/run-1"]),
}


def build(base, new):
    for name, commit in (("base", base), ("new", new)):
        tree = TREES[name]
        if tree.exists():
            # Fails and stops here if the tree has changes that the commit would overwrite.
            subprocess.run(["git", "-C", tree, "checkout", "-q", "--detach", commit], check=True)
        else:
            subprocess.run(["git", "-C", REPO, "worktree", "add", "-q", "--detach", tree, commit], check=True)
        subprocess.run(["cargo", "build", "--release", "--locked", "--example", "verify_pass", "--example", "draft"], cwd=tree / CRATE, check=True)
        state = subprocess.run(["git", "-C", tree, "status", "--short", "--untracked-files=no"], capture_output=True, text=True).stdout
        head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        print(name, head, state or "clean")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "commits.json").write_text(json.dumps({"base": base, "new": new}) + "\n")


def program(name, example):
    target = TREES[name] / CRATE / "target/release/examples" / example
    if not target.exists():
        raise SystemExit(f"{target} is missing: check the target folder")
    return target


def one(bed, steady, part, name, label):
    """One process. Its timed interval goes from its first line to its last."""
    example, arguments = PARTS[part]
    bed.before(label)
    lines = []
    with bed.during(label) as run, open(OUT / f"{label}.err", "w") as errors:
        child = subprocess.Popen([program(name, example), *map(str, arguments)], stdout=subprocess.PIPE, stderr=errors, text=True)
        for line in child.stdout:
            lines.append((steady.now(), line))
        code = child.wait()
    (OUT / f"{label}.tsv").write_text("".join(line for _, line in lines))
    if code:
        raise SystemExit(f"{label} ended with {code}: {OUT / f'{label}.err'}")
    # The header follows the load of the model.
    header = "kind\t" if part == "pass" else "arm\t"
    start = next(at for at, line in lines if line.startswith(header))
    verdict = run.verdict([(start, lines[-1][0])])
    print(label, "accepted" if verdict["accepted"] else f"REFUSED: {verdict['reasons']}",
          {key: round(verdict[key], 2) for key in ("mhz", "clock_share", "gpu_c_max", "busy_s") if key in verdict}, flush=True)
    return verdict["accepted"]


def measure(part):
    sys.path.insert(0, str(TREES["base"] / "benchmarks"))
    from tools import steady

    runs = [f"{part}-{place}-{name}" for place, name in enumerate(ORDER, 1)]
    if any((OUT / f"{run}.tsv").exists() for run in runs):
        raise SystemExit(f"{OUT} has runs of this part: move them aside first")
    try:
        with steady.Testbed(OUT) as bed:
            refused = [run for run in runs if not one(bed, steady, part, run.rpartition("-")[2], run)]
            for attempt in (2, 3):
                again = [f"{run}.{attempt}" for run in refused]
                refused = [run for run, label in zip(refused, again) if not one(bed, steady, part, run.rpartition("-")[2], label)]
    except steady.Refused as error:
        raise SystemExit(f"refused: {error}")
    table(part)


def figures(part, path):
    found = {}
    for line in path.read_text().splitlines():
        cells = line.split("\t")
        if part == "pass" and len(cells) > 4 and cells[1] in ("up", "down"):
            found.setdefault((cells[0], int(cells[2])), {})[cells[1]] = float(cells[3])
        if part == "draft" and len(cells) == 5 and cells[4:] and " of " in cells[4]:
            found[(cells[0], 0)] = {"gpu": float(cells[1])}
    return {key: statistics.mean(values.values()) for key, values in found.items()}


def table(part):
    arms = {"base": [], "new": []}
    refused = {"base": 0, "new": 0}
    for path in sorted(OUT.glob(f"{part}-*.verdict.json")):
        label = path.name.removesuffix(".verdict.json")
        name = re.search(r"-(base|new)", label)[1]
        if json.loads(path.read_text())["accepted"]:
            arms[name].append(figures(part, OUT / f"{label}.tsv"))
        else:
            refused[name] += 1
    print("accepted", {name: len(runs) for name, runs in arms.items()}, "refused", refused)
    if min(map(len, arms.values())) < 4:
        print("FEWER THAN FOUR ACCEPTED RUNS OF AN ARM: these figures do not count")
    if not all(arms.values()):
        return
    print("what\trows\tbase\tnew\tchange\trange base\trange new\tresolved")
    for key in arms["base"][0]:
        if any(key not in run for runs in arms.values() for run in runs):
            continue
        base, new = ([run[key] for run in arms[name]] for name in ("base", "new"))
        change = statistics.mean(new) - statistics.mean(base)
        ranges = [max(values) - min(values) for values in (base, new)]
        print(f"{key[0]}\t{key[1]}\t{statistics.mean(base):.3f}\t{statistics.mean(new):.3f}\t{change:+.3f}\t{ranges[0]:.3f}\t{ranges[1]:.3f}"
              f"\t{'yes' if abs(change) > max(ranges) else 'no'}")


if __name__ == "__main__":
    words = sys.argv[1:]
    if words[:1] == ["build"] and len(words) == 3:
        build(*words[1:])
    elif len(words) == 1 and words[0] in PARTS:
        measure(words[0])
    elif words[:1] == ["table"] and len(words) == 2 and words[1] in PARTS:
        table(words[1])
    else:
        raise SystemExit(__doc__)

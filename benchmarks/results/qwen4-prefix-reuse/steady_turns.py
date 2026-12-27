"""Time conversations of LWIE under the rule of benchmarks/steady.md, one process for each visit of an arm.

  PYTHONPATH=REPO/benchmarks python3 steady_turns.py OUT turn|generate TURNS MODEL PROMPTS SETTINGS.json CELLS ROUNDS [ARMS]

ARMS are the values of `prefix_snapshots` in the order of the processes, 3003 0330 for ABBA BAAB.
OUT/results.jsonl gets every line of `turns` with its process, its interval and the verdict of the process.
A refused process runs again once at the end. Its lines stay, marked. OUT keeps all records.
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

from tools import steady


def process(bed, out, label, command):
    """The lines of one process, each with the interval of its request."""
    bed.before(label)
    lines = []
    with bed.during(label) as run, (out / f"{label}.err").open("w") as errors:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
        for text in child.stdout:
            end = steady.now()
            line = json.loads(text)
            # `turns` prints a line as soon as its reply has ended.
            line |= {"start_ns": end - round((line["first_seconds"] + line["seconds"]) * 1e9), "end_ns": end}
            lines.append(line)
        if child.wait():
            raise SystemExit(f"{label} failed, see {out / label}.err")
    verdict = run.verdict([(line["start_ns"], line["end_ns"]) for line in lines])
    return [line | {"process": label, "accepted": verdict["accepted"], "reasons": verdict["reasons"]} for line in lines]


def summary(lines, mode):
    counted = [line for line in lines if line["accepted"] and line["arm"] not in ("first visit", "first turn")]
    groups = {}
    for line in counted:
        groups.setdefault((line["cell"], str(line["arm"])), []).append(line)
    for (cell, arm), rows in sorted(groups.items()):
        figures = {"first_s": [row["first_seconds"] for row in rows], "prompt_ms": [row["prompt_ms"] for row in rows]}
        if mode == "generate":
            figures["tok/s"] = [(row["tokens"] - 1) / row["seconds"] for row in rows]
        text = "  ".join(f"{name} {statistics.median(values):.3f} ({min(values):.3f} to {max(values):.3f})" for name, values in figures.items())
        print(f"{cell}  arm {arm}  n {len(rows)}  cached {rows[0]['cached_tokens']} of {rows[0]['prompt_tokens']}  slots {rows[0]['slots']}  {text}")
    replies = {}
    for line in counted:
        replies.setdefault((line["cell"], line["round"]), set()).add(line["reply"])
    if mode == "generate":
        print("replies that differ between arms:", sum(len(found) > 1 for found in replies.values()), "of", len(replies))
    refused = {line["process"]: line["reasons"] for line in lines if not line["accepted"]}
    print("refused:", refused or "none")


def main(out, mode, turns, model, prompts, settings, cells, rounds, arms="3003 0330"):
    out = Path(out)
    out.mkdir(parents=True)
    base = json.loads(Path(settings).read_text())
    arms = arms.replace(" ", "")
    lines = []
    with steady.Testbed(out) as bed:
        waiting = [(f"{place + 1:02}-copies-{arm}", arm) for place, arm in enumerate(arms)]
        again = []
        while waiting or again:
            if not waiting:
                waiting, again = again, None
            label, arm = waiting.pop(0)
            own = out / f"{label}.settings.json"
            own.write_text(json.dumps(base | {"prefix_snapshots": int(arm)}))
            found = process(bed, out, label, [turns, model, prompts, cells, rounds, mode, str(own)])
            lines += found
            with (out / "results.jsonl").open("a") as file:
                file.writelines(json.dumps(line) + "\n" for line in found)
            if not found[0]["accepted"] and again is not None:
                again.append((label + "-again", arm))
    summary(lines, mode)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Time conversations of LWIE under the rule of benchmarks/steady.md, one process for each visit of an arm.

  PYTHONPATH=REPO/benchmarks python3 steady_turns.py OUT turn|generate TURNS MODEL PROMPTS SETTINGS.json CELLS ROUNDS [ARMS]

ARMS names the arm of each process in their order, 3003 0330 for ABBA BAAB: a digit is a value of
`prefix_snapshots`, `r` takes three copies out of the image reserve, `s` has no copy and a store smaller by three.
`o` keeps three tables in memory and leaves none unused, `m` reads them from their files and leaves 434 MB unused,
`e` has the draft's two tables in memory, `M` is `m` with three copies, and `a` has one copy and 384 MB: the module's defaults before 0.58.20-alpha.
`b` is `a` with a process below Splash's at every length: its store keeps one size, and the process grows with keys and values only.
`w` is `b` with 360 MB less, to hold less wired memory than Splash too.
`i` lends keys and values 700 MB of the image model's room, so long contexts keep their slots.
OUT/results.jsonl gets every line of `turns` with its process, its interval and the verdict of the process.
A refused process runs again once at the end. Its lines stay, marked. OUT keeps all records.
"""
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from tools import splash, steady

# The bytes of three copies, and the defaults that `r` and `s` lower by them.
COPIES = 3 * 65_937_696
ARMS = {str(count): {"prefix_snapshots": count} for count in range(9)}
ARMS["r"] = {"prefix_snapshots": 3, "image_reserve": 901_939_200 - COPIES}
ARMS["s"] = {"prefix_snapshots": 0, "memory_ceiling": 20_030_000_000 - COPIES}
LESS = {"stream_embedding": True, "stream_draft": True, "short_saving": 434_000_000}
ARMS["o"] = {"prefix_snapshots": 0, "stream_embedding": False, "stream_draft": False, "short_saving": 0}
ARMS["m"] = LESS | {"prefix_snapshots": 0}
ARMS["e"] = ARMS["m"] | {"stream_draft": False}
ARMS["M"] = LESS | {"prefix_snapshots": 3}
ARMS["a"] = ARMS["m"] | {"prefix_snapshots": 1, "short_saving": 384_000_000}
# The keys and values of 131,072 tokens past the first 12,288.
ARMS["b"] = ARMS["a"] | {"memory_ceiling": 19_800_000_000, "short_saving": 29 * 45_219_840}
ARMS["w"] = ARMS["b"] | {"memory_ceiling": 19_440_000_000}
ARMS["i"] = ARMS["a"] | {"image_reserve": 201_939_200, "short_saving": 1_084_000_000}


def swap():
    return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout.strip()


def sample(child, footprints, wired):
    """The footprint ten times a second, with the highest one of the process so far, and the Mac's wired memory once."""
    while child.poll() is None:
        if len(footprints) % 10 == 0:
            wired.append((steady.now(), splash.wired()))
        if found := splash.usage(child.pid):
            footprints.append((steady.now(), found["phys_footprint"], found["lifetime_max_phys_footprint"]))
        time.sleep(0.1)


def process(bed, out, label, command):
    """The lines of one process, each with the interval of its request."""
    bed.before(label)
    lines, before, idle = [], swap(), splash.wired()
    with bed.during(label) as run, (out / f"{label}.err").open("w") as errors:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1)
        watch = threading.Thread(target=sample, args=(child, footprints := [], wired := []))
        watch.start()
        for text in child.stdout:
            end = steady.now()
            line = json.loads(text)
            # `turns` prints a line as soon as its reply has ended.
            line |= {"start_ns": end - round((line["first_seconds"] + line["seconds"]) * 1e9), "end_ns": end}
            lines.append(line)
        failed = child.wait()
        watch.join()
        if failed:
            raise SystemExit(f"{label} failed, see {out / label}.err")
    verdict = run.verdict([(line["start_ns"], line["end_ns"]) for line in lines])
    highest = max(most for _, _, most in footprints)
    for line in lines:
        line["footprint"] = max(own for at, own, _ in footprints if line["start_ns"] <= at <= line["end_ns"])
        # Above what was wired before the process. None for a request too short for a sample.
        line["wired"] = max((held - idle for at, held in wired if held and line["start_ns"] <= at <= line["end_ns"]), default=None)
        line |= {"process_footprint": highest, "swap": [before, swap()]}
    return [line | {"process": label, "accepted": verdict["accepted"], "reasons": verdict["reasons"]} for line in lines]


def summary(lines, mode):
    counted = [line for line in lines if line["accepted"] and line["arm"] not in ("first visit", "first turn")]
    groups = {}
    for line in counted:
        groups.setdefault((line["cell"], str(line["arm"])), []).append(line)
    for (cell, arm), rows in sorted(groups.items()):
        figures = {"first_s": [row["first_seconds"] for row in rows], "prompt_ms": [row["prompt_ms"] for row in rows]}
        if mode == "generate":
            figures["ms a cycle"] = [1e3 * row["seconds"] / row["speculation"]["cycles"] for row in rows]
            figures["tok/s"] = [(row["tokens"] - 1) / row["seconds"] for row in rows]
        held = [row["wired"] / 1e9 for row in rows if row["wired"]]
        wired = f"{statistics.median(held):.3f} (highest {max(held):.3f})" if held else "none"
        text = "  ".join(f"{name} {statistics.median(values):.3f} ({min(values):.3f} to {max(values):.3f})" for name, values in figures.items())
        print(f"{cell}  arm {arm}  n {len(rows)}  cached {rows[0]['cached_tokens']} of {rows[0]['prompt_tokens']}  slots {rows[0]['slots']}  peak {statistics.median(row['footprint'] for row in rows) / 1e9:.3f} (highest {max(row['footprint'] for row in rows) / 1e9:.3f}, process {max(row['process_footprint'] for row in rows) / 1e9:.3f}) GB  wired {wired} GB  misses {statistics.median(row['speculation']['missing_experts'] for row in rows)}  {text}")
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
            own.write_text(json.dumps(base | ARMS[arm]))
            found = process(bed, out, label, [turns, model, prompts, cells, rounds, mode, str(own)])
            if mode == "generate":
                # `turns` knows an arm by its copies alone.
                found = [line if line["arm"] == "first visit" else line | {"arm": arm} for line in found]
            lines += found
            with (out / "results.jsonl").open("a") as file:
                file.writelines(json.dumps(line) + "\n" for line in found)
            if not found[0]["accepted"] and again is not None:
                again.append((label + "-again", arm))
    summary(lines, mode)


if __name__ == "__main__":
    main(*sys.argv[1:])

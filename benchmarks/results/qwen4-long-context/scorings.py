"""Times near against exact scores of the token blocks on the steady testbed.

  PYTHONPATH=benchmarks python3 benchmarks/results/qwen4-long-context/scorings.py run LONG_CONTEXT MODEL SEQUENCES OUT
  PYTHONPATH=benchmarks python3 benchmarks/results/qwen4-long-context/scorings.py report OUT

Each process of the example `long_context` runs both ways in mirrored turns over the
same tokens. A length and its rows count only if the testbed accepts their own interval.
"""
import collections
import json
import statistics
import subprocess
import sys
from pathlib import Path

from tools import steady

PROCESSES = 4
OPTIONS = ["--prompt", "--scorings", "--at", "24000,32000,40000,48000,64000,97000", "--rows", "4,6,8", "--passes", "24"]


def run(program, model, sequences, out):
    out = Path(out)
    with steady.Testbed(out) as bed:
        for process in range(1, PROCESSES + 1):
            label = f"scorings-{process}"
            print(label, "started at", round(bed.before(label)["gpu_c"]), "C", flush=True)
            windows, lines = {}, []
            with bed.during(label) as samples, (out / f"{label}.err").open("w") as errors:
                child = subprocess.Popen([program, model, sequences, *OPTIONS], stdout=subprocess.PIPE, stderr=errors, text=True)
                for line in child.stdout:
                    lines.append(line)
                    kind, *place = line.rstrip("\n").split("\t")
                    if kind in ("begin", "end"):
                        windows.setdefault("\t".join(place), []).append(steady.now())
                code = child.wait()
            (out / f"{label}.tsv").write_text("".join(lines))
            if code:
                raise SystemExit(f"{label} ended with {code}: see {label}.err")
            samples.verdict(list(windows.values()))
            verdicts = {place: steady.judge(samples.samples, [window]) for place, window in windows.items()}
            (out / f"{label}.windows.json").write_text(json.dumps(verdicts, indent=2) + "\n")
    report(out)


def report(out):
    out, found, refused = Path(out), collections.defaultdict(list), []
    for path in sorted(out.glob("scorings-*.tsv")):
        verdicts = json.loads(path.with_suffix(".windows.json").read_text())
        for place, verdict in verdicts.items():
            if not verdict["accepted"]:
                refused.append(f"{path.stem} {place}: {'; '.join(verdict['reasons'])}")
                continue
            rows = [line.split("\t")[1:] for line in path.read_text().splitlines() if line.startswith(f"scoring\t{place}\t")]
            exact, near = ([float(row[column]) for row in rows] for column in (3, 4))
            changes = [b - a for a, b in zip(exact, near)]
            found[tuple(map(int, place.split("\t")))].append((statistics.mean(exact), statistics.mean(near), statistics.median(changes), sum(int(row[7]) for row in rows), verdict))
    print("| Tokens | Rows | Exact, ms | Near, ms | Median change of each process, ms | Missing experts | Highest GPU, C | Clock share |")
    print("| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for (tokens, rows), runs in sorted(found.items()):
        exact, near = (statistics.mean(one[column] for one in runs) for column in (0, 1))
        changes = ", ".join(f"{one[2]:+.2f}" for one in runs)
        print(f"| {tokens:,} | {rows} | {exact:.2f} | {near:.2f} | {changes} | {sum(one[3] for one in runs)} | {max(one[4]['gpu_c_max'] for one in runs):.0f} | {min(one[4]['clock_share'] for one in runs):.2f} |")
    print("\nRefused intervals:", "; ".join(refused) or "none")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](*sys.argv[2:])

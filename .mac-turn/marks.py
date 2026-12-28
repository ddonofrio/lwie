"""Runs a program that prints `begin NAME` and `end NAME` around what it times, a verdict of the testbed for each.

PYTHONPATH=benchmarks python3 marks.py OUT LABEL PROGRAM ARGUMENTS...
Ends with 3 if the testbed refused an interval.
"""
import subprocess
import sys
from pathlib import Path

from tools import steady


def main(out, label, *command):
    out = Path(out)
    begun, windows = {}, {}
    with steady.Testbed(out) as bed:
        print(label, "starts at", round(bed.before(label)["gpu_c"]), "C", flush=True)
        with bed.during(label) as samples, (out / f"{label}.err").open("w") as errors, (out / f"{label}.tsv").open("w") as lines:
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, text=True)
            for line in child.stdout:
                now = steady.now()
                lines.write(line)
                what, _, name = line.strip().partition("\t")
                if what == "begin":
                    begun[name] = now
                elif what == "end":
                    windows[name] = (begun[name], now)
            if code := child.wait():
                raise SystemExit(f"{label} ended with {code}: see {label}.err")
        samples.verdict(list(windows.values()))
        refused = 0
        with (out / f"{label}.intervals.tsv").open("w") as table:
            for name, window in windows.items():
                verdict = steady.judge(samples.samples, [window])
                refused += not verdict["accepted"]
                line = f"{name}\t{(window[1] - window[0]) / 1e9:.1f} s\t{'accepted' if verdict['accepted'] else 'REFUSED ' + '; '.join(verdict['reasons'])}"
                print(line)
                table.write(line + "\n")
    print((out / f"{label}.tsv").read_text())
    return 3 if refused or not windows else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

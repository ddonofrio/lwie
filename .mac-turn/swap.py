"""Swap in use before each process started and before it stopped, in MiB. swap.py processes.jsonl..."""
import json
import sys
from pathlib import Path

from tools import versus_report

for path in map(Path, sys.argv[1:]):
    if not path.exists():
        continue
    print(path.parent.name)
    start = {}
    for row in versus_report.lines(path):
        if "swap" in row:
            pair = [versus_report.swap_bytes(text) for text in row["swap"]]
        elif row["event"] == "start":
            start[row["process"]] = row["before"]["swap_bytes"]
            continue
        elif row["event"] == "end":
            pair = [start[row["process"]], row["swap_after_bytes"]]
        else:
            continue
        before, after = (value / (1 << 20) for value in pair)
        print(f"  {row['process']:28} {before:8.1f} {after:8.1f} {after - before:+8.1f}")

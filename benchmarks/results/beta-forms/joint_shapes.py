"""Issue 317: two requests at once, before and after the kernel shapes for two rows. With and without the prediction head.

    joint_shapes.py PROTOCOL run OLD NEW       folders that battery.py built. Four rounds, turned, with OLD twice in each
    joint_shapes.py PROTOCOL compare OLD NEW   the replies after the prompts, each round against OLD of the same round"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import battery  # noqa: E402
from cases import FOUND, LWIE, LWIE_MTP  # noqa: E402

old, new = (Path(path).resolve() for path in sys.argv[3:])
ARMS = {"old": (old, "runs"), "new": (new, "runs"), "again": (old, "again")}
CASES, ROUNDS = [FOUND[name] for name in ("scale-code-10000-x2", "pair-code-50000-x2")], (1, 2, 3, 4)
if sys.argv[2] == "run":
    for turn in ROUNDS:
        for case in CASES:
            for engine in (LWIE, LWIE_MTP):
                for work, series in list(ARMS.values())[::1 if turn % 2 else -1]:
                    battery.measure(work, [(turn, case, engine)], series)
else:
    for case in CASES:
        for engine in (LWIE, LWIE_MTP):
            seconds, replies = {}, []
            for name, (work, series) in ARMS.items():
                for turn in ROUNDS:
                    for folder in sorted((work / series).glob(f"{turn}-{case.name}-{engine}-[0-9]")):
                        found = battery.observe(work, folder)
                        if found["accepted"]:
                            seconds[name, turn] = found["visits"][0]["generation_ns"] / 1e9
                            replies.append([one["ids"] for one in json.loads((folder / "stdout.jsonl").read_text().splitlines()[0])["outputs"]])
            print("JOINT", case.name, engine, "old", [round(seconds[key], 3) for key in seconds if key[0] == "old"], "replies equal", all(one == replies[0] for one in replies), len(replies))
            for name in ("new", "again"):
                change = [100 * (seconds[name, turn] / seconds["old", turn] - 1) for turn in ROUNDS if (name, turn) in seconds and ("old", turn) in seconds]
                print("JOINT", case.name, engine, name, [f"{one:+.2f}%" for one in change], f"median {statistics.median(change):+.2f}%")

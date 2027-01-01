"""One process of every LWIE arm of the Qwen3.5 series at one commit, each reply against the stored ones.

  stored_replies.py PROTOCOL WORK run       PROTOCOL is the protocol folder of omnicoder-m5-pro-v5, WORK a folder that
                                            its battery.py has built. A finished process does not run again.
  stored_replies.py PROTOCOL WORK compare OTHER   the tokens and times beside those of another run of the series
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import battery  # noqa: E402
from cases import CASES, DEFAULT, LWIE, LWIE_MTP  # noqa: E402

work = Path(sys.argv[2]).resolve()
# Alone and without a head, nothing that this checks has changed.
plan = [(1, case, arm) for case in CASES for arm in (LWIE_MTP, DEFAULT, LWIE)
        if arm in case.arms and (arm != LWIE or case.lanes > 1)]


def visits(root, case, arm):
    for folder in sorted((root / "runs").glob(f"*-{case.name}-{arm}-[0-9]")):
        if (folder / "record.json").is_file():
            return [json.loads(line) for line in (folder / "stdout.jsonl").read_text().splitlines()]


def generation(visit):
    first = min(r["first_token_ns"] for r in visit["requests"])
    return (max(r["last_token_ns"] for r in visit["requests"]) - first) / 1e9


if sys.argv[3] == "run":
    battery.measure(work, plan)
else:
    other = Path(sys.argv[4]).resolve()
    for _, case, arm in plan:
        ours, theirs = visits(work, case, arm), visits(other, case, arm)
        if not ours:
            print("STORED", case.name, arm, "no run")
            continue
        theirs = theirs or [dict(visit, outputs=[dict(ids=None)] * case.lanes) for visit in ours]
        references = [battery.read(work / lane[1])["ids"] if lane[1] and "ids" in battery.read(work / lane[1]) else None
                      for lane in battery.lanes_of(work, case)]

        def part(a, b):
            if a is None or b is None:
                return "none stored"
            return "equal" if a == b else next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

        for number, (mine, before) in enumerate(zip(ours, theirs), 1):
            print("STORED", case.name, arm, f"visit={number}",
                  "beside_llama", [part(o["ids"], r) for o, r in zip(mine["outputs"], references)],
                  "beside_before", [part(o["ids"], b["ids"]) for o, b in zip(mine["outputs"], before["outputs"])],
                  f"seconds={generation(mine):.3f} before={generation(before):.3f}")

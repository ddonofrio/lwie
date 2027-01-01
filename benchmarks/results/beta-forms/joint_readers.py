"""Issue 311: which change parts the greedy joint prose replies? No times.

    joint_readers.py WORK OLD OUT    WORK and OLD are series folders that battery.py built, of the commit in question and of a06dd3ec

Prose requests of 10,000 tokens with the draft head, 2, 4 and 8 at once: the commit with its own reader (`auto`) and with
`attention_matrix=off`, and the old commit. Every process serves its requests twice. Then each of the eight alone, by both readers."""

import json
import os
import subprocess
import sys
from pathlib import Path

work, old, out = (Path(path).resolve() for path in sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)


def replies(name, root, lanes, options):
    said = out / f"{name}.jsonl"
    if not said.exists():
        job = json.loads((root / f"runs/1-prose-prose-10000-x{max(2, len(lanes))}-lwie-mtp-1/job.json").read_text())
        job |= dict(concurrency=len(lanes), explicit=True, options=options,
                    input_files=[str(work / f"inputs/derived/scale-prose-10000-{lane}.json") for lane in lanes])
        env = {key: os.environ[key] for key in ("PATH", "TMPDIR", "HOME", "LANG") if key in os.environ}
        done = subprocess.run([str(root / "bin/several/benchmark")], input=json.dumps(job), capture_output=True, text=True, env=env)
        if done.returncode:
            raise SystemExit(f"{name}: {done.stderr[-800:]}")
        kept = [dict(ids=[reply["ids"] for reply in visit["outputs"]], reader=visit["observed"]["options"]["attention_matrix"],
                     rows=[request["joint"] for request in visit["requests"]]) for visit in map(json.loads, done.stdout.splitlines())]
        said.write_text("".join(json.dumps(visit) + "\n" for visit in kept))
    return [json.loads(line) for line in said.read_text().splitlines()]


def part(one, other):
    return "equal" if one == other else next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))


def beside(one, other):
    return [part(a, b) for a, b in zip(one["ids"], other["ids"])]


found = {}
for count in (2, 4, 8):
    lanes = range(1, count + 1)
    for name, root, options in (("auto", work, {}), ("off", work, {"attention_matrix": "off"}), ("old", old, {})):
        found[count, name] = replies(f"x{count}-{name}", root, lanes, options)
        print("JOINT", f"x{count}", name, "reader", found[count, name][0]["reader"], "second visit", beside(*found[count, name]), flush=True)
for reader, options in (("auto", {}), ("off", {"attention_matrix": "off"})):
    alone = [replies(f"alone-{lane}-{reader}", work, [lane], options)[0] for lane in range(1, 9)]
    found[1, reader] = [dict(ids=[visit["ids"][0] for visit in alone])]
print("ALONE", "auto beside off", beside(found[1, "auto"][0], found[1, "off"][0]))
for count in (2, 4, 8):
    first = {name: found[count, name][0] for name in ("auto", "off", "old")}
    print("JOINT", f"x{count}", "auto beside off", beside(first["auto"], first["off"]), "off beside old", beside(first["off"], first["old"]),
          "auto beside old", beside(first["auto"], first["old"]))
    print("JOINT", f"x{count}", "beside each alone: auto", beside(first["auto"], found[1, "auto"][0]), "off", beside(first["off"], found[1, "off"][0]))

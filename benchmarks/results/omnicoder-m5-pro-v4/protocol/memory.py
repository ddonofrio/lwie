"""Measure the memory that each engine takes from the Mac, in the same way for both. Run after the main schedule.

The resident size of a process leaves out most of what LWIE holds on the GPU. Memory in use by the GPU is wired,
whoever allocated it, so this program reads the wired memory of the whole Mac before each process and while it
generates. The difference belongs to that process, because nothing else runs.
"""

import argparse
import fcntl
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from study import CANDIDATE, SERVED, STOCK, STUDIES
import conditions
from preflight import CONFIG, GEN
from run import capacity_of, room
from tools.metrics import require
from tools.runner import capture, clock
from tools.validate import lines, read, utc, write

SIZES = (10_000, 50_000)
ARMS = (STOCK, CANDIDATE, STOCK + "-mtp", CANDIDATE + "-mtp", SERVED)


def wired():
    """Wired bytes of the whole Mac."""
    text = subprocess.run(["vm_stat"], capture_output=True, check=True, text=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", text)[1])
    return page * int(re.search(r"Pages wired down:\s+(\d+)", text)[1])


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.done = [], threading.Event()

    def run(self):
        while not self.done.wait(0.5):
            self.rows.append([clock(), wired()])


def folder_of(work, iteration, arm, size):
    """The first round has no prefix, because it ran before a second one was planned."""
    return work / "memory" / (("" if iteration == 1 else f"{iteration}-") + f"{arm}-{size // 1000}k")


def once(work, bed, study, arm, size, iteration):
    folder = folder_of(work, iteration, arm, size)
    folder.mkdir(parents=True)
    experiment = read(work / "experiments" / STUDIES[study] / "experiment.json")
    engine = experiment["engines"][arm]
    case = next(c for c in experiment["cases"] if c["case_id"] == f"code-{size}-1024-x1")
    source = work / "source" / study
    lane = case["lanes"][0]
    write(folder / "job.json", dict(
        model=experiment["model"]["gguf"]["path"], input_files=[str(source / lane["tokens"]["path"])],
        libraries=[p["path"] for p in engine["libraries"]], configuration=CONFIG, generation=GEN,
        options=engine["options"], explicit=False, decoding="greedy", concurrency=1,
        context_capacity=capacity_of(study), input_tokens=size, output_tokens=1024,
        mtp=engine["mtp"], draft_depth=engine["draft_depth"], draft_model=engine["draft_model"]))
    room(work, study, 1)
    (work / "conditions/memory").mkdir(parents=True, exist_ok=True)
    bed.before(f"memory/{folder.name}")
    time.sleep(3)
    before = [wired() for _ in range(5)]
    sampler = Sampler()
    sampler.start()
    code = capture(engine["command"], folder, 1400)
    sampler.done.set()
    sampler.join()
    time.sleep(3)
    after = wired()
    rows = list(lines(folder / "stdout.jsonl"))
    require(code == 0 and len(rows) == 2, f"{folder.name} ended with {code}: {(folder / 'stderr.txt').read_text()[-600:]}")
    base = sorted(before)[2]
    visits = {}
    for row in rows:
        r = row["requests"][0]
        seen = [value - base for at, value in sampler.rows if r["first_token_ns"] <= at <= r["last_token_ns"]]
        visits[row["visit"]] = dict(peak=max(seen), lowest=min(seen), samples=len(seen), gpu_allocated_bytes=row.get("gpu_allocated_bytes"),
                                    same=row["outputs"] == [read(source / lane["reference"]["path"])])
    record = dict(at=utc(), round=iteration, arm=arm, input_tokens=size, before=before, after=after, visits=visits)
    write(folder / "record.json", record)
    print(utc(), folder.name, " ".join(f"{k} {v['peak'] / 2**30:.2f} GiB (lowest {v['lowest'] / 2**30:.2f}, same {v['same']})" for k, v in visits.items()),
          f"left after {(after - base) / 2**30:.2f} GiB", flush=True)


def measure(work, iteration):
    """One round over every arm and size. The second one runs backwards."""
    cases = [(size, arm) for size in SIZES for arm in ARMS]
    with (work / "experiments/.machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with conditions.tool(work) as bed:
            for size, arm in cases if iteration % 2 else cases[::-1]:
                if (work / "stop").exists():
                    return
                if not (folder_of(work, iteration, arm, size) / "record.json").exists():
                    once(work, bed, "served" if arm == SERVED else "individual", arm, size, iteration)


def export(work, folder):
    """Copy the evidence of these processes without the names of the programs that ran beside them."""
    from archive import pack
    from publish import staged

    require(not folder.exists(), "Fresh output directory")
    require(len(list((work / "memory").glob("*/record.json"))) % (len(SIZES) * len(ARMS)) == 0, "Every arm and size of a round")
    members = [p for part in ("memory", "conditions/memory") for p in (work / part).rglob("*") if p.is_file()]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        pack(stage, folder, staged(work, members, stage))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("measure", "export"))
    cli.add_argument("--to", type=Path, help="Folder of the exported evidence")
    cli.add_argument("--round", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    if args.action == "export":
        export(args.work.resolve(), args.to)
    else:
        measure(args.work.resolve(), args.round)

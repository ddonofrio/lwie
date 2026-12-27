"""Measure several requests at once with MTP through LWIE's joint loop. Run after the main schedule.

The main schedule drives the drafts of one request at a time. This one uses the binary of
`parallel/install.py` and one llama.cpp process a round, which ties it to the values of the main schedule.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from study import CANDIDATE, SERIES, STOCK, STUDIES
import conditions
from measure import exclusion
from preflight import CONFIG, GEN
from run import capacity_of, published, room, stock_builds
from tools.metrics import require
from tools.runner import capture, clock, snapshot
from tools.validate import digest, lines, read, utc, write

ARM = CANDIDATE + "-mtp"
CONTROL = STOCK + "-mtp"
CASES = [("scale", 2), ("scale", 4), ("scale", 8), ("pair", 2), ("scale", 1), ("pair", 1)]
ROUNDS = 2
TRIES = 3


def order(iteration):
    """The control and then every case. The second round runs backwards."""
    row = [("scale", 2, CONTROL)] + [(study, width, ARM) for study, width in CASES]
    return row if iteration % 2 else row[::-1]


def name_of(iteration, study, width, arm):
    return f"{iteration}-{study}-x{width}-{arm}"


def build(work):
    """Build the driver from the measured revision, beside the binaries of the main schedule."""
    facts = read(work / "revisions.json")["current"]
    tree = work / "joint-src" / facts["commit"]
    tree.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(SERIES.parents[2]), "archive", "--format=tar", facts["commit"]],
                             capture_output=True, check=True).stdout
    subprocess.run(["tar", "-xf", "-", "-C", str(tree)], input=archive, check=True)
    log = subprocess.run([os.sys.executable, "-B", str(SERIES / "parallel/install.py"), str(tree)],
                         capture_output=True, check=True, text=True).stdout
    env = {k: v for k, v in os.environ.items() if not k.startswith("LWIE_")}
    env["CARGO_TARGET_DIR"] = str(work / "target/current-joint")
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "lwie-module-qwen35/bench-mtp",
                    "-p", "lwie-module-qwen35", "-p", "lwie", "--example", "benchmark", "--lib"],
                   cwd=tree, env=env, check=True)
    folder = work / "current/joint"
    folder.mkdir()
    out = work / "target/current-joint/release"
    for file in ("examples/benchmark", "liblwie_module_qwen35.dylib"):
        shutil.copy2(out / file, folder)
    write(work / "joint-build.json", dict(
        version=facts["version"], commit=facts["commit"], compiler=facts["compiler"], instrument=log.splitlines(),
        binary=digest(folder / "benchmark"), library=digest(folder / "liblwie_module_qwen35.dylib")))


def engine_of(work, arm, study):
    if arm == CONTROL:
        return stock_builds(published(study))[CONTROL]
    folder = work / "current/joint"
    built = read(work / "joint-build.json")
    require(digest(folder / "benchmark") == built["binary"], "The built driver")
    head = work / "heads/head.gguf"
    return dict(command=[str(folder / "benchmark")], options={}, mtp=True, draft_depth=4,
                libraries=[dict(path=str(folder / "liblwie_module_qwen35.dylib"))],
                draft_model=dict(path=str(head), sha256=digest(head)))


def lanes_of(work, study, width):
    experiment = read(work / "experiments" / STUDIES[study] / "experiment.json")
    case = next(c for c in experiment["cases"] if c["concurrency"] == width)
    return case, work / "source" / study


def once(work, bed, base, key, series="joint", engine=None, note=None):
    """Run one process, compare every token with the stock reference and judge both visits."""
    iteration, study, width, arm, attempt = key
    folder = work / series / f"{name_of(iteration, study, width, arm)}-{attempt}"
    folder.mkdir(parents=True)
    case, source = lanes_of(work, study, width)
    engine, mtp = engine or engine_of(work, arm, study), arm.endswith("-mtp")
    write(folder / "job.json", dict(
        model=read(work / "builds.json")["models"]["plain"]["path"],
        input_files=[str(source / lane["tokens"]["path"]) for lane in case["lanes"]],
        libraries=[p["path"] for p in engine["libraries"]], configuration=CONFIG, generation=GEN,
        options=engine["options"], explicit=False, decoding="greedy", concurrency=width,
        context_capacity=capacity_of(study), input_tokens=case["input_tokens"], output_tokens=1024,
        mtp=mtp, draft_depth=4 if mtp else 0, draft_model=engine["draft_model"] if mtp else None))
    room(work, study, width)
    label = f"{series}/{folder.name}"
    (work / "conditions" / series).mkdir(parents=True, exist_ok=True)
    bed.before(label)
    before = snapshot(base)
    with bed.during(label) as run:
        code = capture(engine["command"], folder, 1400)
    rule = exclusion(before, snapshot(base))
    rows = list(lines(folder / "stdout.jsonl"))
    require(code == 0 and len(rows) == 2, f"{folder.name} ended with {code}: {(folder / 'stderr.txt').read_text()[-600:]}")
    expected = [read(source / lane["reference"]["path"]) for lane in case["lanes"]]
    visits = {}
    for row in rows:
        found = run.verdict([(row["batch_start_ns"], row["batch_end_ns"])])
        same = [got == want for got, want in zip(row["outputs"], expected, strict=True)]
        visits[row["visit"]] = dict(
            verdict=found, same=same, batch_start_ns=row["batch_start_ns"], batch_end_ns=row["batch_end_ns"],
            gpu_allocated_bytes=row.get("gpu_allocated_bytes"),
            outputs_sha256=[hashlib.sha256(json.dumps(o["ids"]).encode()).hexdigest() for o in row["outputs"]],
            requests=[{k: r[k] for k in ("arrival_ns", "prefill_start_ns", "prefill_end_ns", "first_token_ns",
                                         "last_token_ns", "delivery_end_ns", "actual_input", "actual_output")}
                      | dict(joint=r.get("joint")) for r in row["requests"]])
    record = dict(at=utc(), round=iteration, study=study, concurrency=width, case_id=case["case_id"], arm=arm,
                  attempt=attempt, rule=rule, visits=visits, **(note or {}))
    record["accepted"] = not rule and all(not v["verdict"]["reasons"] for v in visits.values())
    write(folder / "record.json", record)
    first = visits["first"]
    span = (max(r["last_token_ns"] for r in first["requests"]) - min(r["first_token_ns"] for r in first["requests"])) / 1e9
    print(utc(), folder.name, "accepted" if record["accepted"] else "refused", rule,
          "same" if all(all(v["same"]) for v in visits.values()) else "DIFFERENT",
          f"request {(first['batch_end_ns'] - first['batch_start_ns']) / 1e9:.2f} s,",
          f"generation {width * 1023 / span:.2f} tokens/s", [v["verdict"]["reasons"] for v in visits.values()], flush=True)
    return record["accepted"]


def measure(work, rounds):
    conditions.freeze(work, conditions.rule())
    with (work / "experiments/.machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = clock(), time.time_ns()
        with conditions.tool(work) as bed:
            for iteration in rounds:
                for study, width, arm in order(iteration):
                    done = [read(p) for p in (work / "joint").glob(name_of(iteration, study, width, arm) + "-*/record.json")]
                    if any(r["accepted"] for r in done):
                        continue
                    for attempt in range(len(done) + 1, len(done) + 1 + TRIES):
                        if (work / "stop").exists():
                            print(utc(), "Stopped before the next process.", flush=True)
                            return
                        if once(work, bed, base, (iteration, study, width, arm, attempt)):
                            break


def export(work, folder, series="joint", build="joint-build.json"):
    """Copy the evidence of these processes without the names of the programs that ran beside them."""
    from archive import pack
    from publish import staged

    require(not folder.exists(), "Fresh output directory")
    members = [work / build]
    members += [p for part in (series, f"conditions/{series}") for p in (work / part).rglob("*") if p.is_file()]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp).resolve()
        pack(stage, folder, staged(work, members, stage))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("build", "measure", "export"))
    cli.add_argument("--to", type=Path, help="Folder of the exported evidence")
    cli.add_argument("--rounds", type=int, nargs="+", default=[1, 2])
    args = cli.parse_args()
    root = args.work.resolve()
    if args.action == "build":
        build(root)
    elif args.action == "export":
        export(root, args.to)
    else:
        measure(root, args.rounds)

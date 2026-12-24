"""Prepare, check and execute the study on the Mac, one process at a time."""

import argparse
import fcntl
import shutil
import tarfile
import time
from pathlib import Path

from study import (AGAIN, BASE, CANDIDATE, MTP, PAST, PLAIN, REPEATED, REST_S, SERVED, SPARES, STUDIES, Study, cases,
                   groups, manifest, repeated, round_events, rounds_of)
from archive import member_name
from measure import exclusion
from preflight import CONFIG, GEN, capabilities
from tools.ledger import Ledger
from tools.metrics import require
from tools.runner import capture, clock, freeze, launch, pins, snapshot
from tools.validate import HOME, digest, lines, read, utc, validate, write

# Beside the model and its lanes, a process can hold the prediction head and the scratch of
# eight prompt blocks that share weight expansions. Every process waits for the same room.
HEAD_BYTES = 840_000_000
PROMPT_BYTES = 810_000_000
LEAVE_FREE = 1024**3
SHORT = 10_000
# From 90,000 tokens the current version shares expansions between eight blocks. The pilot
# checks that path with the largest allocation before the long schedule starts.
LONG = 110_000


def capacity_of(study):
    return cases(study)[0]["context_capacity"]


# Builds ---------------------------------------------------------------------

def folders(shape):
    """Binary folder of each arm. `shape` is single, parallel or served."""
    if shape == "served":
        return {SERVED: "current/plain"}
    if shape == "parallel":
        return {arm: ("past" if arm.startswith(PAST) else "current") + "/parallel" for arm in PLAIN + MTP}
    return {CANDIDATE: "current/plain", PAST: "past/plain",
            CANDIDATE + "-mtp": "current/mtp", PAST + "-mtp": "past/mtp"}


def shape_of(study):
    return "parallel" if study.removesuffix(AGAIN) in ("pair", "scale") else "served" if study == "served" else "single"


def pin(work):
    """Record the identity of every executable, library and weight file."""
    facts = read(work / "revisions.json")
    out = {}
    known = {}

    def ref(path):
        if path not in known:
            known[path] = digest(path)
        return dict(path=str(path), sha256=known[path])

    for shape in ("single", "parallel", "served"):
        out[shape] = {}
        for arm, name in folders(shape).items():
            source = name.split("/")[0]
            mtp = arm.endswith("-mtp")
            folder = work / name
            binary = ref(folder / "benchmark")
            fact = facts[source]
            private = mtp or shape == "parallel"
            out[shape][arm] = dict(
                name="LWIE", color="#b74b09" if source == "current" else "#1b9e77", adapter="lwie",
                version=fact["version"], commit=fact["commit"], revision_utc=fact["revision_utc"],
                compiler=fact["compiler"],
                flags=["--release", "--locked"] + (["--features", "lwie-module-qwen35/bench-mtp"] if private else []),
                build_path=str(folder), binary=binary, command=[binary["path"]],
                libraries=[ref(folder / "liblwie_module_qwen35.dylib")],
                options={}, mtp=mtp, draft_depth=4 if mtp else 0,
                draft_model=ref(work / "heads/head.gguf") if mtp else None,
            )
    models = {k: ref(work / k / "model.gguf") for k in ("plain", "served")}
    require(models["plain"]["sha256"] == models["served"]["sha256"]
            == read(BASE / "data/evidence/m5-omnicoder-v2/experiment.json")["model"]["gguf"]["sha256"],
            "The weights of the v0.0.1 study")
    require(not (work / "plain/nextn-only.gguf").exists()
            and (work / "served/nextn-only.gguf").is_file(), "Head beside the served model only")
    write(work / "builds.json", dict(engines=out, models=models, heads=ref(work / "served/nextn-only.gguf")))


# Published inputs -----------------------------------------------------------

def inputs(work):
    """Restore the prompts and stock references published with v0.0.1."""
    lanes = {}
    for package, prefixes in (("data", {"individual": "source/inputs"}),
                              ("parallel-data", {k: f"{k}/source/inputs" for k in ("pair", "scale")})):
        evidence = BASE / package / "evidence"
        for item in read(evidence / "volumes.json")["volumes"]:
            volume = evidence / item["name"]
            require(digest(volume) == item["sha256"], "Published evidence volume")
            with tarfile.open(volume, "r:xz") as archive:
                for info in archive:
                    for study, prefix in prefixes.items():
                        if info.isfile() and info.name.startswith(prefix + "/"):
                            name = Path(member_name(Path(info.name))).name
                            dest = work / "source" / study / "inputs" / name
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            with archive.extractfile(info) as src:
                                dest.write_bytes(src.read())
    shutil.copytree(work / "source/individual/inputs", work / "source/served/inputs", dirs_exist_ok=True)
    published = dict(individual="data/evidence/m5-omnicoder-v2",
                     pair="parallel-data/evidence/m5-omnicoder-v2-parallel-51200",
                     scale="parallel-data/evidence/m5-omnicoder-v2-scaling-12288")
    published["served"] = published["individual"]
    for study, name in published.items():
        for case in read(BASE / name / "experiment.json")["cases"]:
            for lane in case["lanes"]:
                path = work / "source" / study / lane["reference"]["path"]
                if case["concurrency"] > 1 and study in ("individual", "served"):
                    continue
                require(digest(path) == lane["reference"]["sha256"]
                        and digest(work / "source" / study / lane["tokens"]["path"]) == lane["tokens"]["sha256"],
                        f"Published lane {lane['fixture_id']}")
                lanes[study, lane["fixture_id"]] = lane
    return lanes


# Unscored check -------------------------------------------------------------

def pilot(work):
    """Run every build once at 10K and the served one at 110K. Check outputs and record the effective settings."""
    lanes = inputs(work)
    builds = read(work / "builds.json")
    base = clock(), time.time_ns()
    log = {}
    for shape, study, size in (("single", "individual", SHORT), ("parallel", "scale", SHORT),
                               ("served", "served", SHORT), ("served", "served", LONG)):
        for arm, engine in builds["engines"][shape].items():
            name = f"{shape}-{arm}-{size // 1000}k"
            lane = lanes[study, f"code-{size}-lane1"]
            source = work / "source" / study
            folder = work / "pilot" / name
            folder.mkdir(parents=True)
            serving = shape == "served"
            write(folder / "job.json", dict(
                model=builds["models"]["served" if serving else "plain"]["path"],
                input_files=[str(source / lane["tokens"]["path"])],
                libraries=[p["path"] for p in engine["libraries"]], configuration=CONFIG, generation=GEN,
                options={}, explicit=False, decoding="greedy",
                concurrency=1, context_capacity=capacity_of(study), input_tokens=size, output_tokens=1024,
                mtp=engine["mtp"], draft_depth=engine["draft_depth"], draft_model=engine["draft_model"]))
            time.sleep(REST_S)
            room(work, study, 1)
            before = snapshot(base)
            code = capture(engine["command"], folder, 1400)
            rows = list(lines(folder / "stdout.jsonl"))
            require(code == 0 and len(rows) == 2, f"{shape} {arm} ended with {code}")
            expected = read(source / lane["reference"]["path"])
            require(all(r["outputs"] == [expected] for r in rows), f"{shape} {arm} differs from the stock reference")
            require(exclusion(before, snapshot(base)) is None, "Quiet host during the pilot")
            seen = rows[0]["observed"]
            require(all(r["requests"][0]["cache_hits"] == 0 for r in rows), "Whole prompt in both visits")
            require((seen["dispatch"]["speculation"] == "adaptive") == serving,
                    f"{shape} {arm} ran {seen['dispatch']['speculation']} speculation")
            engine["options"] = seen["options"]
            log[name] = dict(
                options=seen["options"], settings=seen.get("settings"),
                gpu_allocated_bytes=[r["gpu_allocated_bytes"] for r in rows],
                seconds=[(r["batch_end_ns"] - r["batch_start_ns"]) / 1e9 for r in rows])
            print(utc(), name, log[name]["seconds"], flush=True)
    write(work / "builds.json", builds)
    write(work / "pilot.json", dict(at=utc(), builds_sha256=digest(work / "builds.json"), checks=log))


# Schedule -------------------------------------------------------------------

def prepare(work, again=False):
    lanes = inputs(work)
    require(read(work / "pilot.json")["builds_sha256"] == digest(work / "builds.json"), "Builds checked by the pilot")
    builds = read(work / "builds.json")
    facts = read(work / "revisions.json")
    out = {}
    for study, name in (REPEATED if again else STUDIES).items():
        plain = study.removesuffix(AGAIN)
        shape = shape_of(study)
        base = read(BASE / ("data/evidence/m5-omnicoder-v2" if shape != "parallel" else
                            f"parallel-data/evidence/m5-omnicoder-v2-{'parallel-51200' if plain == 'pair' else 'scaling-12288'}")
                    / "experiment.json")
        base["model"]["gguf"] = builds["models"]["served" if study == "served" else "plain"]
        base["environment"].update(facts["environment"])
        base["environment"]["tools"].update(facts["tools"])
        path = work / "source" / study / "experiment.json"
        chosen = {k: v for k, v in lanes.items() if k[0] == plain}
        created = read(path)["created_at"] if path.exists() else utc()
        if again:
            if not path.exists():
                shutil.copytree(work / "source" / plain / "inputs", path.parent / "inputs", dirs_exist_ok=True)
            m = repeated(study, base, builds["engines"][shape], chosen, created)
        else:
            m = manifest(study, base, builds["engines"][shape], chosen, {}, created)
        if path.exists():
            require(read(path) == m, "Frozen manifest " + name)
        else:
            shutil.copyfile(HOME / "schemas/figures-v1.json", path.parent / "figures-v1.json")
            write(path, m, "xb")
        freeze(path, work / "experiments")
        out[study] = Study(work / "experiments" / name)
    return out


def room(work, study, width):
    """Wait until the model, its lanes, the head and the prompt scratch fit with one GiB to spare."""
    need = 9527501120 + width * (capacity_of(study) * 32768 + 52690944) + HEAD_BYTES + PROMPT_BYTES + LEAVE_FREE
    deadline = clock() + 900_000_000_000
    while True:
        state = capabilities()
        write(work / "admission.jsonl", dict(at=utc(), study=study, width=width, required=need,
                                             available=state["available"], pages=state["pages"]), "ab")
        if need <= state["available"]:
            return
        require(clock() < deadline, f"{study} needs {need} bytes")
        time.sleep(5)


def spoiled(rows):
    """Cases whose round has an excluded process or one without a usable output."""
    return {(row["case_id"], row["iteration"]) for row in rows
            if row["excluded"] or row["status"] not in ("completed", "mismatch")}


def replacements(events, records, again=False):
    """Name the cases that still lack complete rounds after the given iterations."""
    short = set()
    for study, case_id, members in groups(again):
        owners = {owner for owner, _ in members}
        bad = set().union(*(spoiled(records[o]) for o in owners))
        done = {e["iteration"] for o, e in events if o in owners and e["case_id"] == case_id}
        if sum((case_id, i) not in bad for i in done) < rounds_of(again):
            short.add((study, case_id))
    return short


def execute(work, again=False):
    bundles = prepare(work, again)
    rounds = rounds_of(again)
    root = work / "experiments"
    with (root / ".machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledgers = {k: Ledger(b).__enter__() for k, b in bundles.items()}
        try:
            for ledger in ledgers.values():
                ledger.recover()
            records = {k: validate(b) for k, b in bundles.items()}
            refs = {k: pins(b) for k, b in bundles.items()}
            base = clock(), time.time_ns()
            past = []
            failures = 0
            for iteration in range(1, rounds + SPARES + 1):
                only = None if iteration <= rounds else replacements(past, records, again)
                if only is not None and not only:
                    break
                for owner, ev in round_events(iteration, only, again):
                    past.append((owner, ev))
                    b, ledger = bundles[owner], ledgers[owner]
                    if (ev["trial_id"], "first") in ledger.started:
                        continue
                    time.sleep(b.p["rest_s"])
                    room(work, owner, b.cases[ev["case_id"]]["concurrency"])
                    print(utc(), iteration, owner, ev["case_id"], ev["engine"], flush=True)
                    pair = launch(b, ledger, ev, refs[owner], base)
                    folder = b.directory(pair[0])
                    rule = exclusion(read(folder / "host.json"), read(folder / "after.json"))
                    for row in pair if rule else ():
                        ledger.decide(row["run_id"], rule, b.p["exclusion_rules"][rule])
                        row.update(excluded=True, exclusion_reason=rule)
                    records[owner].extend(pair)
                    print(utc(), [(r["visit"], r["status"], r["exclusion_reason"], r["error"]) for r in pair],
                          flush=True)
                    broken = any(r["status"] not in ("completed", "mismatch") for r in pair)
                    failures = failures + 1 if broken else 0
                    require(failures < 3, "Three processes in a row ended without output. Review before resuming.")
        finally:
            for ledger in ledgers.values():
                ledger.__exit__(None, None, None)
    write(work / f"complete{AGAIN if again else ''}.json", dict(at=utc(), studies={
        k: dict(manifest=b.sha, ledger_sha256=digest(b.root / "runs.jsonl"), visits=len(validate(b)))
        for k, b in bundles.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("pin", "pilot", "prepare", "measure"))
    cli.add_argument("--again", action="store_true", help="prepare or measure stock and v0.0.1 again")
    args = cli.parse_args()
    work = args.work.resolve()
    if args.action in ("pin", "pilot"):
        dict(pin=pin, pilot=pilot)[args.action](work)
    else:
        dict(prepare=prepare, measure=execute)[args.action](work, args.again)

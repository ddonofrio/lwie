"""Prepare, check and execute the study on the Mac, one process at a time."""

import argparse
import fcntl
import shutil
import tarfile
import time
from pathlib import Path

from study import (BASE, CANDIDATE, ROUNDS, SERVED, SPARES, STUDIES, Study, cases, groups, manifest, round_events,
                   stock_builds)
from conditions import freeze as freeze_rule, tool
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
LEAVE_DISK = 5 * 1024**3
SHORT = 10_000
# From 90,000 tokens the current version shares expansions between eight blocks. The pilot
# checks that path with the largest allocation before the long schedule starts.
LONG = 110_000


def capacity_of(study):
    return cases(study)[0]["context_capacity"]


# Builds ---------------------------------------------------------------------

def folders(shape):
    """Binary folder of each LWIE arm. `shape` is single, parallel or served."""
    if shape == "served":
        return {SERVED: "current/plain"}
    if shape == "parallel":
        return {arm: "current/parallel" for arm in (CANDIDATE, CANDIDATE + "-mtp")}
    return {CANDIDATE: "current/plain", CANDIDATE + "-mtp": "current/mtp"}


def shape_of(study):
    return "parallel" if study in ("pair", "scale") else "served" if study == "served" else "single"


def published(study):
    """The first study's experiment with the same inputs. It also pins the stock engine."""
    name = dict(pair="parallel-data/evidence/m5-omnicoder-v2-parallel-51200",
                scale="parallel-data/evidence/m5-omnicoder-v2-scaling-12288").get(study, "data/evidence/m5-omnicoder-v2")
    return read(BASE / name / "experiment.json")


def pin(work):
    """Record the identity of every LWIE executable, library and weight file, and check the stock ones."""
    facts = read(work / "revisions.json")
    fact = facts["current"]
    out = {}
    known = {}

    def ref(path):
        if path not in known:
            known[path] = digest(path)
        return dict(path=str(path), sha256=known[path])

    for shape in ("single", "parallel", "served"):
        out[shape] = {}
        for arm, name in folders(shape).items():
            mtp = arm.endswith("-mtp")
            folder = work / name
            binary = ref(folder / "benchmark")
            private = mtp or shape == "parallel"
            out[shape][arm] = dict(
                name="LWIE", color="#b74b09", adapter="lwie",
                version=fact["version"], commit=fact["commit"], revision_utc=fact["revision_utc"],
                compiler=fact["compiler"],
                flags=["--release", "--locked"] + (["--features", "lwie-module-qwen35/bench-mtp"] if private else []),
                build_path=str(folder), binary=binary, command=[binary["path"]],
                libraries=[ref(folder / "liblwie_module_qwen35.dylib")],
                options={}, mtp=mtp, draft_depth=4 if mtp else 0,
                draft_model=ref(work / "heads/head.gguf") if mtp else None,
            )
    for study in ("individual", "pair", "scale"):
        for engine in stock_builds(published(study)).values():
            for item in [engine["binary"], *engine["libraries"], *filter(None, [engine["draft_model"]])]:
                require(ref(Path(item["path"])) == item, f"Pinned stock file {item['path']}")
    models = {k: ref(work / k / "model.gguf") for k in ("plain", "served")}
    require(models["plain"]["sha256"] == models["served"]["sha256"]
            == published("individual")["model"]["gguf"]["sha256"], "The weights of the first study")
    heads = {e["draft_model"]["sha256"] for e in published("individual")["engines"]
             if e["adapter"] == "lwie" and e["draft_model"]}
    require({ref(work / k)["sha256"] for k in ("heads/head.gguf", "served/nextn-only.gguf")} == heads,
            "The prediction head of the first study")
    require(not (work / "plain/nextn-only.gguf").exists()
            and (work / "served/nextn-only.gguf").is_file(), "Head beside the served model only")
    write(work / "builds.json", dict(engines=out, models=models, heads=ref(work / "served/nextn-only.gguf")))


# Published inputs -----------------------------------------------------------

def inputs(work):
    """Restore the prompts and stock references of the first study."""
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
    for study in STUDIES:
        for case in published(study)["cases"]:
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
        arms = builds["engines"][shape]
        stock = {} if shape == "served" else stock_builds(published(study))
        for arm, engine in {**arms, **stock}.items():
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
                options=engine["options"], explicit=False, decoding="greedy",
                concurrency=1, context_capacity=capacity_of(study), input_tokens=size, output_tokens=1024,
                mtp=engine["mtp"], draft_depth=engine["draft_depth"], draft_model=engine["draft_model"]))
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
            if arm in arms:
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

def prepare(work):
    lanes = inputs(work)
    require(read(work / "pilot.json")["builds_sha256"] == digest(work / "builds.json"), "Builds checked by the pilot")
    builds = read(work / "builds.json")
    facts = read(work / "revisions.json")
    out = {}
    for study, name in STUDIES.items():
        shape = shape_of(study)
        base = published(study)
        base["model"]["gguf"] = builds["models"]["served" if study == "served" else "plain"]
        base["environment"].update(facts["environment"])
        base["environment"]["tools"].update(facts["tools"])
        path = work / "source" / study / "experiment.json"
        chosen = {k: v for k, v in lanes.items() if k[0] == study}
        created = read(path)["created_at"] if path.exists() else utc()
        m = manifest(study, base, builds["engines"][shape], chosen, created)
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


def replacements(events, records):
    """Name the cases that still lack complete rounds after the given iterations."""
    short = set()
    for study, case_id, members in groups():
        owners = {owner for owner, _ in members}
        bad = set().union(*(spoiled(records[o]) for o in owners))
        done = {e["iteration"] for o, e in events if o in owners and e["case_id"] == case_id}
        if sum((case_id, i) not in bad for i in done) < ROUNDS:
            short.add((study, case_id))
    return short


def samples(work, bundle, trial):
    return work / "conditions" / bundle.m["experiment_id"] / trial


def judge(work, bundle, ledger, pair, conditions):
    """Exclude both visits of a process that broke a host rule or the measuring rule."""
    folder = bundle.directory(pair[0])
    rule = exclusion(read(folder / "host.json"), read(folder / "after.json"))
    reason = rule and bundle.p["exclusion_rules"][rule]
    if not rule and (reason := conditions.verdict(samples(work, bundle, pair[0]["trial_id"]))):
        rule = "conditions"
    for row in pair if rule else ():
        ledger.decide(row["run_id"], rule, reason)
        row.update(excluded=True, exclusion_reason=rule)
    write(samples(work, bundle, pair[0]["trial_id"]) / "judged.json", dict(rule=rule, reason=reason))


def settle(work, bundles, ledgers):
    """Exclude the process that a stop left without its check, so its case runs again."""
    for key, bundle in bundles.items():
        for row in validate(bundle):
            if not row["excluded"] and not (samples(work, bundle, row["trial_id"]) / "judged.json").exists():
                ledgers[key].decide(row["run_id"], "conditions", "The series stopped before the check of this process")


def execute(work, conditions=None):
    conditions = conditions or tool()
    bundles = prepare(work)
    freeze_rule(work, conditions)
    root = work / "experiments"
    with (root / ".machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledgers = {k: Ledger(b).__enter__() for k, b in bundles.items()}
        try:
            for ledger in ledgers.values():
                ledger.recover()
            settle(work, bundles, ledgers)
            records = {k: validate(b) for k, b in bundles.items()}
            refs = {k: pins(b) for k, b in bundles.items()}
            base = clock(), time.time_ns()
            past = []
            failures = 0
            for iteration in range(1, ROUNDS + SPARES + 1):
                only = None if iteration <= ROUNDS else replacements(past, records)
                if only is not None and not only:
                    break
                for owner, ev in round_events(iteration, only):
                    past.append((owner, ev))
                    b, ledger = bundles[owner], ledgers[owner]
                    if (ev["trial_id"], "first") in ledger.started:
                        continue
                    if (work / "stop").exists():
                        print(utc(), "Stopped before the next process. Remove the stop file to continue.", flush=True)
                        return
                    require(shutil.disk_usage(work).free > LEAVE_DISK, "Free disk for the records")
                    room(work, owner, b.cases[ev["case_id"]]["concurrency"])
                    print(utc(), iteration, owner, ev["case_id"], ev["engine"], flush=True)
                    label = f"{owner} {ev['case_id']} {ev['engine']} {ev['iteration']}"
                    folder = samples(work, b, ev["trial_id"])
                    folder.mkdir(parents=True, exist_ok=True)
                    write(folder / "start.json", conditions.before(label))
                    with conditions.during(folder):
                        pair = launch(b, ledger, ev, refs[owner], base)
                    judge(work, b, ledger, pair, conditions)
                    records[owner].extend(pair)
                    print(utc(), [(r["visit"], r["status"], r["exclusion_reason"], r["error"]) for r in pair],
                          flush=True)
                    broken = any(r["status"] not in ("completed", "mismatch") for r in pair)
                    failures = failures + 1 if broken else 0
                    require(failures < 3, "Three processes in a row ended without output. Review before resuming.")
        finally:
            for ledger in ledgers.values():
                ledger.__exit__(None, None, None)
    write(work / "complete.json", dict(at=utc(), studies={
        k: dict(manifest=b.sha, ledger_sha256=digest(b.root / "runs.jsonl"), visits=len(validate(b)))
        for k, b in bundles.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("pin", "pilot", "prepare", "measure"))
    args = cli.parse_args()
    dict(pin=pin, pilot=pilot, prepare=prepare, measure=execute)[args.action](args.work.resolve())

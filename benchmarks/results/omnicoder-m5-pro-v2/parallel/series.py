"""Run one capacity-matched supplement under the shared machine lock."""

import fcntl
import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from campaign import CURRENT, ID, STOCK_REV
from measure import exclusion
from preflight import capabilities, instrumentation
from reference import reference, verify_references
from shapes import ARMS, SHAPES, admit, cases_for, check_schedule, verify_batch
from stock.check_parallel import check_visit
from tools.ledger import Ledger
from tools.metrics import require
from tools.runner import clock, freeze, launch, pins
from tools.validate import digest, lines, read, utc, validate, write

SHORT_SCOPE = "short-v1"
VISITS = ("first", "reset")
SHORT_PROTOCOL = dict(repetitions=1, default_check=None, rest_s=5, aa_blocks=1, warmups=1)


def parent_cut(root):
    marker = read(root / "parent-cut.json")
    require(marker["scope"] == SHORT_SCOPE and marker["manifest"] == digest(root / "parent.json")
            and type(marker["visits"]) is int and marker["visits"] > 0
            and datetime.fromisoformat(marker["at"]).utcoffset() == timedelta(0),
            "Frozen short-v1 parent cut")
    return marker


def short_events(manifest):
    protocol = manifest["protocol"]
    require(not manifest["synthetic"] and protocol["visits"] == list(VISITS)
            and all(protocol[k] == v for k, v in SHORT_PROTOCOL.items()),
            "One-round descriptive protocol")
    events = {}
    for index, case in enumerate(manifest["cases"]):
        require(tuple(case["arms"]) == ARMS and not any(
            manifest["engines"][arm]["unsupported"] for arm in ARMS
        ), "All four arms must be runnable")
        # Retain the standard measure event IDs. The short plan has no control,
        # calibration or warm-up events despite the schema minima.
        pair_id = f"case{index}-measure-1"
        for order, arm in enumerate(ARMS, start=1):
            trial_id = f"{pair_id}-{order}"
            events[trial_id] = dict(case_id=case["case_id"], phase="measure", iteration=1,
                                    order=order, engine=arm, trial_id=trial_id,
                                    pair_id=pair_id, warmup=False)
    return events


def load_short_plan(root, bundle, *, create=False):
    parent_cut(root)
    events = short_events(bundle.m)
    plan = dict(scope=SHORT_SCOPE, manifest_sha256=bundle.sha,
                parent_cut_sha256=digest(root / "parent-cut.json"), events=list(events.values()))
    path = bundle.root / "short-plan.json"
    if create and not path.exists():
        require(not (bundle.root / "runs.jsonl").exists() and not (bundle.root / "evidence").exists(),
                "Freeze the descriptive plan before opening its ledger")
        write(path, plan, "xb")
    require(read(path) == plan, "Replay the frozen descriptive event plan")
    bundle.events = events
    return bundle


def check_coverage(events, rows):
    by_visit = {(r["trial_id"], r["visit"]): r for r in rows}
    expected = {(trial, visit) for trial in events for visit in VISITS}
    require(len(by_visit) == len(rows) and by_visit.keys() == expected
            and all(row["status"] == "completed" and not row["excluded"]
                    and all(row[k] == v for k, v in events[trial].items())
                    for (trial, _), row in by_visit.items()), "Complete descriptive coverage")
    return by_visit


def wait(w, shape, key, width):
    deadline = clock() + 900_000_000_000
    while True:
        stats = capabilities()
        stats.update(admit(shape, stats["available"]))
        write(w / "admission.jsonl", dict(at=utc(), key=key, width=width, **stats), "ab")
        if width in stats["admitted"]:
            return stats
        if clock() >= deadline:
            raise TimeoutError(f"{key} needs {stats['required'][str(width)]} bytes with reserve")
        time.sleep(5)


def config(root, shape):
    parent = read(root / "parent.json")
    parent_cut(root)
    require(parent["experiment_id"] == ID, "Frozen parent manifest")
    binaries = {name: sha for sha, name in (line.split() for line in
                (root / "final-pins").read_text().splitlines())}

    def pin(name, original=None):
        checksum = binaries[name]
        if original is not None:
            require(original["sha256"] == checksum, "Match the parent weights and stock libraries")
        return {"sha256": checksum, "path": str(root / name)}

    parent["model"]["gguf"] = pin("model.gguf", parent["model"]["gguf"])
    parent["model"]["chat_template"] = "OmniCoder coding prefix. See inputs.json and the frozen tokens."
    engines = {k: parent["engines"][k] for k in ARMS}
    for key, e in engines.items():
        stock = key.startswith("llama")
        require(e["commit"] == (STOCK_REV if stock else CURRENT), "Pinned engine commit")
        build = "draft" if stock else CURRENT + "/target/release"
        if stock:
            e["libraries"] = [pin("draft/" + Path(x["path"]).name, x) for x in e["libraries"]]
            binary = pin("draft/adapter")
        else:
            e["libraries"] = [pin(build + "/liblwie_module_qwen35.dylib")]
            binary = pin(build + "/examples/benchmark")
            e["flags"] = ["--release", "--locked", "--features", "lwie-module-qwen35/bench-mtp"]
        if e["mtp"]:
            e["draft_model"] = pin("draft/combined.gguf" if stock else "draft/head.gguf",
                                   e["draft_model"])
        e.update(unsupported={}, binary=binary, command=[binary["path"]], build_path=str(root / build))
    cases = cases_for(shape)
    check_schedule(shape, cases)
    parent.update(engines=engines, experiment_id=shape.name, parent=ID, cases=cases,
                  hypothesis_id="OMNI-M5-02-" + shape.group.upper(),
                  objective="Measure synchronized independent coding lanes against a fresh matched single request")
    rule = parent["protocol"]
    rule.update(SHORT_PROTOCOL, timeout_s=3600,
                stopping_rule="Run one descriptive process per case and arm. Require both native visits and preserve failed observations.")
    rule["declared_differences"].extend([
        f"Child experiment with {shape.capacity} positions per sequence for every arm and control.",
        "The private SDK measurement module uses the pinned resident sequence kernels. Its load descriptor includes the lane count.",
        "LWIE prefills in sequence order and releases the first tokens at a shared barrier. Plain decoding uses joint passes.",
        "LWIE alternates complete fixed-depth verifications across active sequences. Stock batches the active lanes.",
        "The separate short-v1 event plan schedules only iteration 1 of measure. One A/A block and one warm-up are schema minima and are not launched. Each result describes a single observed process.",
    ])
    return parent


def check_inputs(root, w, shape):
    source = w / "source"
    (source / "inputs").mkdir(exist_ok=True, parents=True)
    records = read(root / "inputs.json")["cases"]
    refs = {}
    for i in range(1, max(shape.counts) + 1):
        key = f"code-{shape.length}-lane{i}"
        rec = records[key]
        token = rec["tokens"]
        require(token["path"] == f"inputs/{key}.json", "Exact source lane filename")
        dest = source / token["path"]
        if not dest.exists():
            shutil.copyfile(root / "prompts" / dest.name, dest)
        require(digest(dest) == token["sha256"] and len(read(dest)) == shape.length,
                "Exact prompts from the parent")
        refs[key] = rec
    require(len({x["tokens"]["sha256"] for x in refs.values()}) == len(refs), "Independent lanes")
    return refs

def prepare(root, w, shape):
    m = config(root, shape)
    refs = check_inputs(root, w, shape)
    plan = w / "preflight/plan.json"
    engine, model = m["engines"]["llama"], m["model"]["gguf"]
    for pinned in [engine["binary"], *engine["libraries"], model]:
        require(digest(Path(pinned["path"])) == pinned["sha256"], "Reference identities")
    if not plan.exists():
        hardware = wait(w, shape, "preflight", max(shape.counts))
        plan.parent.mkdir(exist_ok=True)
        write(plan, dict(
            created_at=utc(), hardware=hardware, checks=instrumentation(),
            capacity=shape.capacity, inputs=refs, cases=list(refs), engine=engine, model=model,
            generation=m["generation"], configuration=m["configuration"],
            parent_sha256=digest(root / "parent.json"), pins_sha256=digest(root / "final-pins"),
            parent_cut_sha256=digest(root / "parent-cut.json"),
            instrumentation_sha256=digest(root / "instrumentation.sha256"),
        ), "xb")
    spec = read(plan)
    require(spec["engine"] == engine and spec["inputs"] == refs
            and spec["model"] == model and spec["pins_sha256"] == digest(root / "final-pins")
            and spec["parent_sha256"] == digest(root / "parent.json")
            and spec["parent_cut_sha256"] == digest(root / "parent-cut.json")
            and spec["instrumentation_sha256"] == digest(root / "instrumentation.sha256"),
            "Preflight frozen inputs")
    base = clock(), time.time_ns()
    for key in spec["cases"]:
        if not (w / "source/inputs" / (key + "-ref.json")).exists():
            time.sleep(5)
            wait(w, shape, key, 1)
        reference(w, shape, spec, key, base, plan)
    verify_references(w, shape)
    source = w / "source"
    shutil.copyfile(root / "figures-v1.json", source / "figures-v1.json")
    for case in m["cases"]:
        for key in spec["cases"][:case["concurrency"]]:
            rec = refs[key]
            name = f"inputs/{key}-ref.json"
            case["lanes"].append(dict(
                fixture_id=key, source_sha256=rec["source_sha256"], tokens=rec["tokens"],
                reference={"path": name, "sha256": digest(source / name)}))
    m["created_at"] = spec["created_at"]
    m["hardware"]["limits"] = f"Metal reports 20426.26 MB. Admission budget {spec['hardware']['available']} B."
    manifest = source / (shape.name + ".json")
    if manifest.exists():
        require(m == read(manifest), "Resume the frozen parallel experiment")
    else:
        write(manifest, m, "xb")
    b = load_short_plan(root, freeze(manifest, root / "experiments"), create=True)
    require(len(b.events) == len(shape.counts) * len(ARMS), "Complete short parallel schedule")
    return b

def verify_process(b, shape, event, pair):
    n = b.cases[event["case_id"]]["concurrency"]
    d = b.directory(pair[0])
    job = read(d / "job.json")
    raw = list(lines(d / "stdout.jsonl"))
    require(len(raw) == len(pair) == 2 and
            (raw[0]["visit"], raw[1]["visit"]) == VISITS
            and raw[0]["load_ns"] > 0 and raw[0]["reset_ns"] == 0
            and raw[1]["load_ns"] is None and raw[1]["reset_ns"] > 0
            and raw[0]["batch_end_ns"] <= raw[1]["batch_start_ns"]
            and raw[0]["outputs"] == raw[1]["outputs"], "Two native visits with a real reset")
    for result, native in zip(pair, raw):
        require(result["status"] == "completed" and not result["excluded"]
                and native["visit"] == result["visit"],
                f"Verify native visit {result['run_id']}")
        verify_batch(shape, n, native["requests"], job["mtp"])
        if event["engine"].startswith("llama"):
            check_visit(job, native, native["visit"])
            continue
        seen = native["observed"]
        dispatch = seen["dispatch"]
        require(seen["settings"]["sequences"] == dispatch["sequences"] == n, "Resident lanes")
        expected = "explicit" if job["explicit"] else "automatic"
        require(seen["selection"] == expected, "Public SDK selection")
        pair_stats = dispatch["pair"]
        require(pair_stats["screens"] == 0, "Greedy target uses the full vocabulary")
        if n == 2:
            require(pair_stats["first_projection_cache"] and pair_stats["five_bit_vocabulary"],
                    "Retain the approved default eligibility")
            if not job["mtp"]:
                require(pair_stats["saves"] + pair_stats["restores"] == 1023,
                        "Account for all paired projection dispatches")


def verify_all(b, shape, rows):
    check_schedule(shape, list(b.cases.values()))
    require(b.events == short_events(b.m), "Only the frozen descriptive schedule")
    by_trial = check_coverage(b.events, rows)
    for trial, event in b.events.items():
        pair = [by_trial[trial, v] for v in VISITS]
        verify_process(b, shape, event, pair)


def run(root, key):
    shape = SHAPES[key]
    w = root / key
    w.mkdir(exist_ok=True)
    b = prepare(root, w, shape)
    with Ledger(b) as ledger:
        ledger.recover()
        rows = validate(b)
        require(all(r["status"] == "completed" for r in rows), "Review each incomplete attempt")
        refs = pins(b)
        base = clock(), time.time_ns()
        for event in b.events.values():
            trial = event["trial_id"]
            if (trial, "first") in ledger.started:
                previous = [r for r in rows if r["trial_id"] == trial]
                verify_process(b, shape, event, previous)
                continue
            time.sleep(b.p["rest_s"])
            width = b.cases[event["case_id"]]["concurrency"]
            wait(w, shape, trial, width)
            print(utc(), key, trial, event["case_id"], event["engine"], flush=True)
            pair = launch(b, ledger, event, refs, base)
            d = b.directory(pair[0])
            rule = exclusion(read(d / "host.json"), read(d / "after.json"))
            if rule:
                for row in pair:
                    ledger.decide(row["run_id"], rule, b.p["exclusion_rules"][rule])
                    row.update(excluded=True, exclusion_reason=rule)
            rows.extend(pair)
            print(utc(), [(r["visit"], r["status"], r["exclusion_reason"],
                           r["validation"]["first_mismatch"]) for r in pair], flush=True)
            verify_process(b, shape, event, pair)
    rows = validate(b)
    verify_all(b, shape, rows)
    out = w / "campaign-complete.json"
    if not out.exists():
        write(out, dict(scope=SHORT_SCOPE, manifest=b.sha, visits=len(rows), at=utc(),
                        short_plan_sha256=digest(b.root / "short-plan.json")), "xb")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for switch in ("LWIE_FIRST_PROJECTION_CACHE", "LWIE_PAIRED_SAMPLING"):
        require(switch not in os.environ, "Use the module defaults")
    with (root / ".machine.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for key in ("pair", "scale"):
            run(root, key)

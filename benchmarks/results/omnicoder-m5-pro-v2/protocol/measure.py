"""Execute a predeclared campaign with one native process and one writer."""

import fcntl
import sys
import time
from pathlib import Path

from campaign import ID, create
from preflight import wait_for_capacity
from tools.aggregate import controls
from tools.ledger import Ledger
from tools.matrix import standard
from tools.metrics import require
from tools.runner import clock, launch, pins
from tools.validate import digest, lines, read, utc, validate, write


def schedule(cases):
    cells = [(c["case_id"], arm) for c in cases for arm in c["arms"]]
    require(len(set(cells)) == len(cells) == 65, "Complete A through E matrix")
    return cells


def exclusion(start, end):
    for reading in (start, end):
        if "AC Power" not in reading["power"]:
            return "power"
        if reading["pressure"] != "1":
            return "pressure"
        expected = [
            "No thermal warning level",
            "No performance warning level",
            "No CPU power status",
        ]
        if not all(message in reading["thermal"] for message in expected):
            return "thermal"
    if (
        end["monotonic_ns"] <= start["monotonic_ns"]
        or abs(end["drift"] - start["drift"]) > 100_000_000
    ):
        return "clock"
    return None


def gate(bundle, event, rows):
    for row in rows:
        if row["phase"] in ("aa", "warmup", "default-check"):
            require(
                row["status"] == "completed" and not row["excluded"],
                f"Check control {row.get('run_id')}",
            )
    if event["phase"] == "warmup" and event["order"] == event["iteration"] == 1:
        for visit in bundle.p["visits"]:
            error = controls(bundle, bundle.cases[event["case_id"]], rows, visit)
            require(error is None, f"{event['case_id']} {visit} {error}")


def verify_references(work):
    refs = set()
    for name in ["preflight", "preflight-d"]:
        folder = work / name
        plan = read(folder / "plan.json")
        sha = digest(folder / "plan.json")
        trials = list(lines(folder / "attempts.jsonl"))
        require(
            [(row["name"], row["visit"]) for row in trials]
            == [(key, v) for key in plan["cases"] for v in ("first", "reset")],
            "All preflight visits in order",
        )
        for r in trials:
            key = r["name"]
            require(
                r["manifest_sha256"] == sha and r["status"] == "completed",
                f"Preflight outcome for {key}",
            )
            require(
                all(digest(folder / key / p) == v for p, v in r["evidence"].items()),
                "Frozen preflight evidence",
            )
            prompt = plan["inputs"][key]["tokens"]
            require(
                digest(work / "source" / prompt["path"]) == prompt["sha256"],
                "Source token digest",
            )
            path = work / "source" / "inputs" / f"{key}-ref.json"
            require(digest(path) == r["reference_sha256"], "Reference file digest")
            attempts = list(lines(folder / key / "stdout.jsonl"))
            require(
                len(attempts) == 2
                and all(x["outputs"] == [read(path)] for x in attempts),
                "Greedy output replay",
            )
            refs.add(key)
    require(len(refs) == 13, "One reference per runnable fixture")


def prepare(work):
    from preview import load_pilot
    from qualify_pairs import verify

    verify(work / "qualification")
    load_pilot(work)
    verify_references(work)
    b = create(work, ID, standard(), ID + "-pilot", False)
    all_cells = schedule(b.m["cases"])
    unsupported = [
        (case, key)
        for case, key in all_cells
        if case in b.m["engines"][key]["unsupported"]
    ]
    require(len(unsupported) == 16, "Verify capacity at each concurrency")
    require(
        len(b.events) == 16 + 13 * 8 + 49 * 9,
        "Processes including controls and capability events",
    )
    return b


def execute(work):
    b = prepare(work)
    with (b.root.parent / ".machine.lock").open("a") as machine, Ledger(b) as ledger:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.recover()
        rows = validate(b)
        refs = pins(b)
        base = clock(), time.time_ns()
        for event in b.events.values():
            trial = event["trial_id"]
            if (trial, "first") in ledger.started:
                continue
            gate(b, event, rows)
            if event["iteration"]:
                time.sleep(b.p["rest_s"])
                wait_for_capacity(work, trial)
            print(utc(), trial, event["case_id"], event["engine"], flush=True)
            pair = launch(b, ledger, event, refs, base)
            if event["iteration"]:
                directory = b.directory(pair[0])
                rule = exclusion(
                    read(directory / "host.json"), read(directory / "after.json")
                )
                if rule:
                    for row in pair:
                        ledger.decide(row["run_id"], rule, b.p["exclusion_rules"][rule])
                        row.update(excluded=True, exclusion_reason=rule)
            rows.extend(pair)
            print(
                utc(),
                [
                    (
                        r["visit"],
                        r["status"],
                        r["exclusion_reason"],
                        r["validation"]["first_mismatch"],
                    )
                    for r in pair
                ],
                flush=True,
            )
    records = validate(b)
    require(len(records) == 2 * len(b.events), "Complete ledger")
    write(
        work / "campaign-complete.json",
        dict(manifest=b.sha, visits=len(records), at=utc()),
        "xb",
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2:] == ["prepare"]:
        print(prepare(root).sha)
    else:
        require(len(sys.argv) == 2, "Supply the campaign work directory")
        execute(root)

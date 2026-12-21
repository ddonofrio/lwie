"""Freeze and run the descriptive single-round child of the interrupted campaign."""

import argparse
import fcntl
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

from campaign import ID
from measure import exclusion, schedule, verify_references
from preflight import wait_for_capacity
from tools.ledger import Ledger
from tools.metrics import require
from tools.runner import clock, freeze, launch, pins
from tools.validate import Bundle, digest, lines, read, utc, validate, write

CHILD = ID + "-short"
PROCESSES = 41
GROUP_REST = 25


def child_manifest(parent, created_at):
    m = deepcopy(parent)
    m.update(
        experiment_id=CHILD,
        parent=ID,
        created_at=created_at,
        objective="Describe one matched round for single-lane code at 30K through 110K, including the 100K historical build, and the 10K prose and conversation draft paths",
    )
    p = m["protocol"]
    p.update(
        aa_blocks=1,
        repetitions=1,
        warmups=1,
        default_check=None,
        rest_s=5,
        stopping_rule="Execute only the 41 measurement processes named in short-plan.json. Retain each first and reset outcome. The parent retains its original capacity records and completed controls.",
    )
    p["declared_differences"].extend(
        [
            "The child runs the first measurement round for 30K through 110K code, including the 100K historical build, and 10K prose and conversation. The child has 41 processes and 82 visits.",
            "A/A and warm-up counts satisfy the manifest schema. The child runs zero A/A, warm-up, default-check and capacity events. The parent contains the 10K and 20K code results, its completed controls and all 16 capacity events.",
            "Allow 5 seconds between processes in the same prompt-size group and 25 seconds after each prompt-size group, including on resume. The closure log identifies the charting window.",
            "The single-round observations are descriptive. The schema confidence settings do not establish precision or statistical significance for this child.",
        ]
    )
    m["validation"]["thresholds"] = (
        "Exact IDs and bytes and the original host exclusion rules. Report one descriptive observation per visit and engine."
    )
    return m


def active_events(parent, child):
    def selected(event, cases):
        case = cases[event["case_id"]]
        code = case["content_class"] == "code" and 30_000 <= case["input_tokens"] <= 110_000
        diagnostic = case["content_class"] in ("prose", "conversation") and case["input_tokens"] == 10_000
        return (
            event["phase"] == "measure"
            and event["iteration"] == 1
            and case["concurrency"] == 1
            and (code or diagnostic)
        )

    parent_order = [e for e in parent.events.values() if selected(e, parent.cases)]
    child_cells = {
        (e["case_id"], e["engine"]): e
        for e in child.events.values()
        if selected(e, child.cases)
    }
    require(len(parent_order) == len(child_cells) == PROCESSES, "41 child processes")
    events = tuple(child_cells[(e["case_id"], e["engine"])] for e in parent_order)
    require(len({e["trial_id"] for e in events}) == PROCESSES, "Distinct child processes")
    return events


def prepare(work):
    parent = Bundle(work / "experiments" / ID)
    cut_path = work / "parent-cut.json"
    cut = read(cut_path)
    parent_ledger = parent.root / "runs.jsonl"
    require(
        cut["manifest"] == parent.sha
        and cut["scope"] == "short-v1"
        and cut["ledger_sha256"] == digest(parent_ledger)
        and cut["visits"] == sum(1 for _ in lines(parent_ledger)),
        "Preserved parent cut and ledger",
    )
    verify_references(work)
    source = work / "source" / f"{CHILD}.json"
    created_at = read(source)["created_at"] if source.exists() else utc()
    m = child_manifest(parent.m, created_at)
    if source.exists():
        require(read(source) == m, "Frozen child manifest")
    else:
        write(source, m, "xb")
    b = freeze(source, work / "experiments")
    schedule(b.m["cases"])
    events = active_events(parent, b)
    active = dict(
        manifest=b.sha,
        parent_cut_sha256=digest(cut_path),
        scope=cut["scope"],
        processes=PROCESSES,
        visits=2 * PROCESSES,
        rest_s=b.p["rest_s"],
        group_rest_s=GROUP_REST,
        events=list(events),
    )
    plan_path = work / "short-plan.json"
    if plan_path.exists():
        require(read(plan_path) == active, "Frozen child plan")
    else:
        write(plan_path, active, "xb")
    return b, events, plan_path


def finished_processes(rows, events, visits):
    total, incomplete = divmod(len(rows), len(visits))
    expected = [(e["trial_id"], visit) for e in events[:total] for visit in visits]
    actual = [(row["trial_id"], row["visit"]) for row in rows]
    require(not incomplete and actual == expected, "Child ledger follows the active plan")
    return total


def rest_after(cases, previous, following, ordinary_rest):
    if previous is not None:
        size = cases[previous["case_id"]]["input_tokens"]
        if following is None or cases[following["case_id"]]["input_tokens"] != size:
            return size, GROUP_REST
    return None, ordinary_rest


def exclude_process(bundle, ledger, pair):
    directory = bundle.directory(pair[0])
    after = directory / "after.json"
    if not after.is_file():
        return None
    rule = exclusion(read(directory / "host.json"), read(after))
    if rule:
        for row in pair:
            if not row["excluded"]:
                ledger.decide(row["run_id"], rule, bundle.p["exclusion_rules"][rule])
    return rule


def execute(work):
    marker = work / "short-complete.json"
    require(not marker.exists(), "Child measurement already complete")
    b, events, plan_path = prepare(work)
    with (b.root.parent / ".machine.lock").open("a") as machine, Ledger(b) as ledger:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger.recover()
        rows = validate(b)
        finished = finished_processes(rows, events, b.p["visits"])
        for start in range(0, len(rows), 2):
            exclude_process(b, ledger, rows[start : start + 2])
        refs = pins(b)
        base = clock(), time.time_ns()
        for index in range(finished, len(events) + 1):
            previous = events[index - 1] if index else None
            event = events[index] if index < len(events) else None
            size, rest = rest_after(b.cases, previous, event, b.p["rest_s"])
            if size is not None:
                print(utc(), "short-gap", size // 1_000, flush=True)
            time.sleep(rest)
            if event is None:
                break
            wait_for_capacity(work, event["trial_id"])
            print(utc(), event["trial_id"], event["case_id"], event["engine"], flush=True)
            pair = launch(b, ledger, event, refs, base)
            rule = exclude_process(b, ledger, pair)
            print(
                utc(),
                [(r["visit"], r["status"], rule, r["validation"]["first_mismatch"]) for r in pair],
                flush=True,
            )
        records = validate(b)
        require(finished_processes(records, events, b.p["visits"]) == PROCESSES, "Complete child ledger")
        write(
            marker,
            dict(
                manifest=b.sha,
                plan_sha256=digest(plan_path),
                ledger_sha256=digest(ledger.path),
                processes=PROCESSES,
                visits=len(records),
                statuses=dict(Counter(row["status"] for row in records)),
                excluded=sum(row["excluded"] for row in records),
                at=utc(),
            ),
            "xb",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("action", nargs="?", choices=("prepare",), default=None)
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(args.work)[0].sha)
    else:
        execute(args.work)

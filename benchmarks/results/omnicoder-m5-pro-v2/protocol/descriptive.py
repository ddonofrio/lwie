"""Descriptive values for the shorter campaign. Retain all original decisions."""

from collections import Counter
from pathlib import Path

from tools.aggregate import campaign, draws, matched, source_key, summarize
from tools.metrics import require
from tools.validate import digest, validate, write


def count_for(c, individual):
    return 8 if (individual and c["content_class"] == "code" and c["concurrency"] == 1
                 and c["input_tokens"] in (10000, 20000)) else 1


def select(rows, c, visit, n):
    observations = [r for r in rows if r["visit"] == visit and r["case_id"] == c["case_id"]
                    and r["phase"] == "measure"]
    return matched(observations, c["arms"], n)


def diagnostic_sources(rows, c, visit):
    trials = [r for r in rows if r["visit"] == visit and r["case_id"] == c["case_id"]
              and r["phase"] == "measure"]
    by_arm = {r["engine"]: r for r in trials}
    require(c["content_class"] == "conversation" and c["input_tokens"] == 10000
            and len(trials) == 2 and set(by_arm) == {"llama-mtp", "lwie-mtp"}
            and len({r["pair_id"] for r in trials}) == 1
            and all(r["iteration"] == 1 and not r["excluded"] for r in trials)
            and by_arm["llama-mtp"]["status"] == "completed"
            and by_arm["lwie-mtp"]["status"] == "mismatch", "Conversation replay evidence")
    diff = by_arm["lwie-mtp"]["validation"]["first_mismatch"]
    require(diff and diff["unit"] == "token" and diff["index"] == 770 and diff["lane"] == 0
            and diff["expected"][4] == 49813 and diff["actual"][4] == 29262,
            "Match the archived first divergence")
    return {k: [source_key(r)] for k,r in by_arm.items()}


def verify_cell(cell, n):
    for group in ("runs", "controls"):
        require(len(cell[group]) == len({x["run"] for x in cell[group]}) == n, "Exact sample set")
    require(cell["stats"] and all(s["n"] == n for s in cell["stats"].values()), "Metric sample counts")
    if n == 1:
        require(cell["decision"] == "exploratory"
                and all(s["ci95"] is None for s in cell["stats"].values()),
                "One observation supports a descriptive value")


def measured(b, row, rounds, n):
    case = b.cases[row["case_id"]]
    arm = row["engine"]
    ref = b.m["baseline"] if b.m["baseline"] in case["arms"] else case["arms"][0]
    own = [g[arm] for g in rounds]
    controls = [g[ref] for g in rounds]
    resamples = draws(n, b.p["bootstrap_samples"], b.p["bootstrap_seed"])
    stats, differences = summarize(own, controls, resamples, b.p["noise_budget_ns"])
    if ref != b.m["baseline"]:
        stats.pop("speedup", None)
    if n == 1:
        for comparison in differences.values():
            comparison.update(noise=None, decision="exploratory")
    gaps = {metric:"Metric outside this measured scope" for metric in b.figures["definitions"]
            if metric not in stats}
    result = dict(row, runs=[source_key(r) for r in own], controls=[source_key(r) for r in controls],
                  reference=ref, stats=stats, comparisons=differences, gaps=gaps,
                  qualification_gaps=row["gaps"], experiment_id=b.m["experiment_id"],
                  manifest_sha256=b.sha, presentation="observed",
                  decision="exploratory" if n == 1 else row["decision"])
    verify_cell(result, n)
    return result

def summarize_study(parent, *, child=None):
    """Use one provenance and one matched round set at each workload and visit."""
    main = child is not None
    bundles = [parent, child] if main else [parent]
    ledgers = {b.m["experiment_id"]: validate(b) for b in bundles}
    summaries = {b.m["experiment_id"]: campaign(b) for b in bundles}
    by_key = {(key, x["case_id"], x["visit"], x["engine"]): x
              for key, summary in summaries.items() for x in summary["results"]}
    if main:
        require(parent.m["cases"] == child.m["cases"]
                and child.m["parent"] == parent.m["experiment_id"]
                and all(parent.m[k] == child.m[k] for k in (
                    "engines", "configuration", "generation", "model", "hardware", "environment",
                    "figures")), "Identical native conditions across the separate schedules")
    collected = []
    for case in parent.cases.values():
        n = count_for(case, main)
        screen = main and case["concurrency"] > 1
        b = child if main and not screen and n == 1 else parent
        key = b.m["experiment_id"]
        for visit in b.p["visits"]:
            diagnosis = (diagnostic_sources(ledgers[key], case, visit)
                         if main and case["content_class"] == "conversation" else None)
            rounds = None if screen or diagnosis else select(ledgers[key], case, visit, n)
            for arm in case["arms"]:
                row = by_key[(key, case["case_id"], visit, arm)]
                if diagnosis:
                    note = "Conversation held for diagnosis after a target token difference at index 770"
                    collected.append(dict(row, experiment_id=key, manifest_sha256=b.sha,
                        decision="rejected", presentation="parity-diagnostic",
                        runs=[], controls=[], diagnostic_runs=diagnosis[arm], stats={}, comparisons={},
                        gaps={metric:note for metric in b.figures["definitions"]}, issues=[note]))
                elif screen:
                    require(case["case_id"] in b.m["engines"][arm]["unsupported"] and not row["runs"],
                            "Original capacity decision")
                    collected.append(dict(row, experiment_id=key, manifest_sha256=b.sha,
                                          presentation="capacity-check"))
                else:
                    collected.append(measured(b, row, rounds, n))
    all_rows = [r for v in ledgers.values() for r in v]
    expected = 310 if main else len(parent.cases)*8
    require(len(all_rows) == expected, "Exact scheduled first and reset visits")
    summary = dict(summaries[parent.m["experiment_id"]])
    summary.update(
        presentation="observed", protocol_scope="short-v1", scheduled=expected,
        attempts=len(all_rows), results=collected, statuses=Counter(r["status"] for r in all_rows),
        decisions=Counter(r["decision"] for r in collected),
        exclusions=[x for s in summaries.values() for x in s["exclusions"]],
        ledgers={key:{f:s[f] for f in ("manifest_sha256","ledger_sha256","attempts","decisions_sha256")}
                 for key,s in summaries.items()},
        limitations=sorted({g for x in collected for g in [*x["gaps"].values(), *x["issues"]]}),
        analysis_sha256=digest(Path(__file__)))
    write(parent.root / "summary.json", summary)
    return summary

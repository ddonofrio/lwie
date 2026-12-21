"""Generate the v0.0.1 closing report from the two validated v2 releases."""

import argparse
import csv
import gzip
import hashlib
import math
import os
import tarfile
from collections import Counter
from datetime import datetime
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

from descriptive import count_for
from release import checksums
from scope import INDIVIDUAL, PARALLEL, panels
from shapes import SHAPES, check_schedule
from tools.matrix import plan, standard
from tools.metrics import require
from tools.validate import HOME, digest, parse, read


PARENT = "m5-omnicoder-v2"
CHILD = PARENT + "-short"
SCOPE = "short-v1"
DIALOGUE = "conversation-10000-1024-x1"
DIALOGUE_ARMS = {"llama-mtp": "completed", "lwie-mtp": "mismatch"}
DIALOGUE_REPLAY = "data/results/conversation-replay.json"
DIALOGUE_INDEX = 770
DIALOGUE_IDS = [49813, 29262]
VISITS = {"first": "First use", "reset": "After native reset"}
ARMS = {
    "llama": "llama.cpp",
    "llama-mtp": "llama.cpp · MTP",
    "lwie": "LWIE v0.0.1",
    "lwie-mtp": "LWIE v0.0.1 · MTP",
    "lwie-previous": "Earlier LWIE",
}
REVISIONS = {
    "llama": "7b923e60af99239b876f33c192b736623ab573cf",
    "llama-mtp": "7b923e60af99239b876f33c192b736623ab573cf",
    "lwie": "a8eb13d0255e0100f3be0251149dcc1d5dc3f376",
    "lwie-mtp": "a8eb13d0255e0100f3be0251149dcc1d5dc3f376",
    "lwie-previous": "b2ce914ba8efe926723bb76070576975bec55ff0",
}
COUNT_FIELDS = (
    "verification_steps", "draft_tokens_proposed", "draft_tokens_accepted",
    "draft_tokens_rejected", "fallback_tokens", "bonus_tokens",
)
TIMING_FIELDS = ("total_ns", "ttft_ns", "first_interval_ns", "generation_ns")
FIGURES = {
    1: ("single-request-generation", "Single-request generation",
        "Generation starts at the first output. Each response contributes 1,023 intervals."),
    2: ("single-vs-parallel", "Single vs. parallel",
        "One and two 50K requests share the same 51,200-position capacity per lane. The panels show generation and completed requests per hour."),
    3: ("full-request-speedup", "Full-request speedup",
        "Each ratio uses matched stock llama.cpp runs with MTP off at the same input length, capacity and visit. The MTP-on panels use that same denominator."),
    4: ("single-request-prefill", "Single-request prefill",
        "The clock covers formatted input processing through synchronized logits in stock and through fused greedy selection in LWIE."),
    5: ("parallel-prefill", "Parallel prefill",
        "Input throughput uses the shared batch interval. Stock batches prompt work. LWIE records each lane’s prefill and releases first outputs at a shared barrier."),
    6: ("end-to-end-throughput", "End-to-end throughput",
        "Completed requests per hour uses the loaded batch duration from arrival to delivery. The reset visit includes native reset."),
    7: ("scalability", "Scalability",
        "One, two, four and eight independent 10K requests share the 12,288-position capacity per lane. The one-lane control comes from this study."),
    8: ("memory-efficiency", "Memory efficiency",
        "The denominator is peak process RSS sampled during that visit’s generation interval. Metal allocation and whole-run RSS remain separate measurements."),
    10: ("mtp-acceptance", "MTP acceptance",
         "The plotted estimate pools accepted proposals over actual verification calls for the 10K code and prose workloads."),
    11: ("revision-history", "Revision history",
         "The 100K comparison uses the earlier independent LWIE build and the v0.0.1 build under the same frozen workload and visit."),
}


def figure_catalog():
    specs = read(HOME / "schemas" / "figures-v1.json")["figures"]
    selected = {spec["number"]: (spec, panels(spec)) for spec in specs
                if spec["number"] in INDIVIDUAL | PARALLEL}
    require(list(selected) == list(FIGURES), "Complete numbered publication scope")
    return selected


def require_cells(manifest, summary, count):
    expected = {(c["case_id"], arm, visit) for c in manifest["cases"]
                for arm in c["arms"] for visit in VISITS}
    rows = summary["results"]
    indexed = {(r["case_id"], r["engine"], r["visit"]): r for r in rows}
    require(manifest["protocol"]["visits"] == list(VISITS)
            and summary["synthetic"] is False and summary["scheduled"] == summary["attempts"]
            and len(rows) == len(indexed) == len(expected) == count * len(VISITS)
            and indexed.keys() == expected, "Complete measured cell set and both visits")
    return indexed


def scored(row):
    return (row["phase"] == "measure" and row["status"] == "completed" and not row["excluded"]
            and row["validation"]["output_tokens_match"] is True
            and row["validation"]["output_bytes_match"] is True
            and row["validation"]["sampler_match"] is True)


def ledger(path, name, pin, expected, excluded):
    observed, outcomes, scheduled = {}, Counter(), set()
    starts, finishes = [], []
    raw_sha = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for line in stream:
            raw_sha.update(line)
            require(line.endswith(b"\n"), "Complete ledger line")
            row = parse(line)
            run = row["run_id"]
            pair = (row["trial_id"], row["visit"])
            require(run not in observed and pair not in scheduled
                    and row["manifest_sha256"] == pin["manifest_sha256"]
                    and row["experiment_id"] == name, "Original unique visits")
            event = expected.get(row["trial_id"])
            require(event is not None and row["visit"] in VISITS
                    and all(row[k] == v for k, v in event.items()), "Ledger visit belongs to its frozen event")
            scheduled.add(pair)
            outcomes[row["status"]] += 1
            counts = {key: sum(req["mtp"][key] for req in row["requests"]) for key in COUNT_FIELDS}
            eligible = run not in excluded and scored(row)
            observed[run] = dict(case=row["case_id"], engine=row["engine"], visit=row["visit"],
                                 pair=row["pair_id"], trial=row["trial_id"], eligible=eligible,
                                 experiment=name, counts=counts, status=row["status"],
                                 mismatch=row["validation"]["first_mismatch"])
            if eligible:
                starts.append(datetime.fromisoformat(row["started_at"]))
                finishes.append(datetime.fromisoformat(row["ended_at"]))
    require(scheduled == {(t, v) for t in expected for v in VISITS}
            and len(observed) == pin["attempts"] and starts
            and raw_sha.hexdigest() == pin["ledger_sha256"], "Full validated v2 ledger")
    return observed, outcomes, min(starts).date(), max(finishes).date()


def check_runs(result, runs, n):
    require(len(result["runs"]) == len(result["controls"]) == n, "Expected matched rounds")
    for sources, arm in ((result["runs"], result["engine"]),
                         (result["controls"], result["reference"])):
        require(len({source["run"] for source in sources}) == n, "Independent process visits")
        for source in sources:
            raw = runs.get(source["run"])
            require(raw is not None and raw["eligible"] and raw["case"] == result["case_id"]
                    and raw["visit"] == result["visit"] and raw["engine"] == arm
                    and raw["pair"] == source["pair"] and raw["trial"] == source["trial"]
                    and raw["experiment"] == result["experiment_id"], "Admissible scored observation")
    require([r["pair"] for r in result["runs"]] == [r["pair"] for r in result["controls"]],
            "Identical paired rounds")


def check_dialogue(row, runs):
    require(row["presentation"] == "parity-diagnostic" and row["decision"] == "rejected"
            and all(not row[k] for k in ("runs", "controls", "stats"))
            and row["gaps"] and len(row["diagnostic_runs"]) == 1,
            "Dialogue contributes diagnostic evidence only")
    source, = row["diagnostic_runs"]
    attempt = runs.get(source["run"])
    require(attempt is not None and attempt["experiment"] == source["experiment"] == CHILD
            and attempt["case"] == DIALOGUE
            and attempt["engine"] == row["engine"] and attempt["visit"] == row["visit"]
            and attempt["pair"] == source["pair"] and attempt["trial"] == source["trial"]
            and attempt["status"] == DIALOGUE_ARMS[row["engine"]], "Original dialogue attempt")
    if attempt["status"] == "mismatch":
        mismatch = attempt["mismatch"]
        require(mismatch is not None and mismatch["unit"] == "token" and mismatch["lane"] == 0
                and mismatch["index"] == DIALOGUE_INDEX
                and [mismatch["expected"][4], mismatch["actual"][4]] == DIALOGUE_IDS,
                "Verified dialogue divergence")


def dialogue_margins(replay):
    require(replay["experiment"] == CHILD and replay["scope"] == "unscored"
            and replay["case_id"] == DIALOGUE and replay["receipts"] and replay["scores"],
            "Published unscored dialogue evidence")
    for receipt in replay["receipts"]:
        comparisons = receipt["comparisons"]
        require([r["visit"] for r in comparisons] == list(VISITS), "Dialogue replay visit order")
        for r in comparisons:
            diff = r["against_reference_tokens"]
            require(r["actual_tokens"] == 1024
                    and r["against_scored_mtp_tokens"] is None and r["against_scored_mtp_bytes"] is None
                    and diff["index"] == DIALOGUE_INDEX
                    and [diff["expected"][4], diff["actual"][4]] == DIALOGUE_IDS
                    and r["against_reference_bytes"]["index"] == 3258, "Dialogue replay reproduces divergence")
    margins = []
    for index, engine in enumerate(("stock", "lwie")):
        found = set()
        for capture in replay["scores"]:
            probes = capture[engine]
            require([p["visit"] for p in probes] == list(VISITS), "Dialogue score visit order")
            for p in probes:
                scores = p["scores"]
                signed = scores[0] - scores[1]
                margin = signed if index == 0 else -signed
                require(p["ids"] == DIALOGUE_IDS and p["selected"] == DIALOGUE_IDS[index]
                        and p["index"] == DIALOGUE_INDEX and p["position"] == 10_000 + DIALOGUE_INDEX
                        and p["selected_is_pair_max"] is True and margin > 0
                        and math.isfinite(margin) and signed == p["stock_id_minus_lwie_id"],
                        "Scores reproduce the original dialogue selection")
                found.add((tuple(p["score_bits"]), margin))
        require(len(found) == 1, "Identical dialogue scores on first use and reset")
        _, margin = found.pop()
        margins.append(margin)
    return margins


def scoped_events(manifest, name):
    if name == PARENT:
        chosen = islice(plan(manifest), 114)
    else:
        chosen = (e for e in plan(manifest) if e["phase"] == "measure" and e["iteration"] == 1)
        if name == CHILD:
            cases = {c["case_id"]: c for c in manifest["cases"]}
            chosen = (e for e in chosen if cases[e["case_id"]]["concurrency"] == 1
                      and (cases[e["case_id"]]["input_tokens"] >= 30_000
                           or cases[e["case_id"]]["content_class"] != "code"))
    return {e["trial_id"]: e for e in chosen}


def load_series(root, key):
    main = key == "individual"
    if main:
        package, name, summary_path, count = "data", PARENT, "results/summary.json", 65
        ledger_counts = {PARENT: 228, CHILD: 82}
    else:
        shape = SHAPES[key]
        package, name = "parallel-data", shape.name
        summary_path, count = f"results/{key}/summary.json", 4 * len(shape.counts)
        ledger_counts = {name: 2 * count}
    summary = read(root / package / summary_path)
    require(summary["experiment_id"] == name and summary["protocol_scope"] == SCOPE
            and summary["presentation"] == "observed" and set(summary["ledgers"]) == set(ledger_counts)
            and summary["attempts"] == sum(ledger_counts.values()), "Descriptive study and ledger inventory")
    evidence = f"{package}/evidence"
    runs, outcomes, begins, ends, manifests = {}, Counter(), [], [], {}
    excluded = {item["run"] for item in summary["exclusions"]}
    for experiment, attempts in ledger_counts.items():
        pin = summary["ledgers"][experiment]
        path = root / evidence / experiment / "experiment.json"
        m, sha = read(path), digest(path)
        require(m["experiment_id"] == experiment and not m["synthetic"] and m["scope"] == "loaded"
                and m["protocol"]["visits"] == list(VISITS)
                and m["protocol"]["repetitions"] == (8 if experiment == PARENT else 1)
                and sha == pin["manifest_sha256"] and attempts == pin["attempts"],
                "Frozen measured manifest and ledger identity")
        manifests[experiment] = m
        records, status, begin, end = ledger(root / evidence / experiment / "runs.jsonl.gz",
                                             experiment, pin, scoped_events(m, experiment), excluded)
        require(not runs.keys() & records.keys(), "Unique run IDs across ledgers")
        runs.update(records)
        outcomes.update(status)
        begins.append(begin)
        ends.append(end)
    require(dict(outcomes) == summary["statuses"] and excluded <= runs.keys(), "Combined outcomes and exclusions")
    manifest = manifests[name]
    sha = summary["ledgers"][name]["manifest_sha256"]
    require(sha == summary["manifest_sha256"], "Report series identity")
    expected_arms = set(ARMS) if main else set(ARMS) - {"lwie-previous"}
    require(set(manifest["engines"]) == expected_arms
            and all(engine["commit"] == REVISIONS[arm]
                    and engine["mtp"] == arm.endswith("-mtp")
                    and engine["draft_depth"] == (4 if engine["mtp"] else 0)
                    for arm, engine in manifest["engines"].items()), "Versioned builds and effective arms")
    if main:
        child = manifests[CHILD]
        require(child["parent"] == PARENT and all(child[k] == manifest[k] for k in (
            "cases", "engines", "configuration", "generation", "model", "hardware", "environment",
        )), "Short continuation preserves measurement conditions")
        unsupported = {(case, arm) for arm, engine in manifest["engines"].items()
                       for case in engine["unsupported"]}
        expected = {(c["case_id"], a) for c in standard() if c["concurrency"] > 1 for a in c["arms"]}
        workload_fields = ("case_id", "input_tokens", "output_tokens", "concurrency", "decoding", "arms")
        require(manifest["parent"] == PARENT + "-pilot" and unsupported == expected
                and [[case[field] for field in workload_fields] for case in manifest["cases"]]
                    == [[case[field] for field in workload_fields] for case in standard()]
                and all(c["context_capacity"] == 131072 for c in manifest["cases"]),
                "Original 65-cell capacity and admission record")
    else:
        check_schedule(shape, manifest["cases"])
        require(manifest["parent"] == PARENT and not any(e["unsupported"] for e in manifest["engines"].values()),
                "Independent matched parallel experiment")
    rows = require_cells(manifest, summary, count)
    cases = {c["case_id"]: c for c in manifest["cases"]}
    for row in rows.values():
        case = cases[row["case_id"]]
        n = count_for(case, main)
        screen = main and case["concurrency"] > 1
        source = CHILD if main and not screen and n == 1 else name
        require(row["experiment_id"] == source
                and row["manifest_sha256"] == summary["ledgers"][source]["manifest_sha256"],
                "Per-cell source experiment and manifest")
        if screen:
            require(row["presentation"] == "capacity-check" and not row["runs"], "Original capacity-only cell")
        elif main and row["case_id"] == DIALOGUE:
            check_dialogue(row, runs)
        else:
            require(row["presentation"] == "observed" and row["stats"]
                    and all(stat["n"] == n and (stat["ci95"] is None if n == 1 else stat["ci95"] is not None)
                            for stat in row["stats"].values()), "Metric precision from the matching sample count")
            check_runs(row, runs, n)
    return dict(experiment=name, manifest=manifest, manifests=manifests, manifest_sha256=sha,
                summary=summary, results=rows, engines=manifest["engines"], cases=cases, runs=runs,
                first_date=min(begins), last_date=max(ends), evidence=evidence,
                summary_path=f"{package}/{summary_path}")


def verify_point(point, series, visit, mode, metrics):
    key = (point["case_id"], point["arm"], visit)
    row = series["results"].get(key)
    require(row is not None and point["visit"] == visit and point["metric"] in metrics
            and point["manifest_sha256"] == row["manifest_sha256"]
            and point["experiment"] == row["experiment_id"], "Published point scope")
    engine = series["engines"][point["arm"]]
    case = series["cases"][point["case_id"]]
    require((mode is None or engine["mtp"] == mode) and point["mtp"] == str(engine["mtp"])
            and point["revision"] == engine["commit"] and point["build_sha256"] == engine["binary"]["sha256"]
            and point["capacity"] == str(case["context_capacity"])
            and all(point[k] == str(case[k]) for k in ("input_tokens", "output_tokens", "concurrency", "decoding")),
            "Published arm, capacity and workload")
    metric = point["metric"]
    require(row["presentation"] == "observed" and metric not in row["gaps"] and metric in row["stats"],
            "Published observed metric")
    stat = row["stats"][metric]
    n = stat["n"]
    limits = stat["ci95"]
    require((n == 1 and limits is None and not point["low"] and not point["high"])
            or (n == 8 and limits is not None
                and [float(point[k]) for k in ("low", "high")] == list(limits)),
            "Intervals require eight matched rounds")
    require(float(point["value"]) == float(stat.get("estimate", stat["median"]))
            and int(point["n"]) == n
            and point["run_ids"].split() == [source["run"] for source in row["runs"]]
            and point["reference_runs"].split() == [source["run"] for source in row["controls"]],
            "Published value, confidence limits and run identities")
    if "runs" in series:
        check_runs(row, series["runs"], n)
    return row


def format_panel(root, stem, label, title, records, *, dialogue=False):
    cover = read(root / (stem + ".missing.json"))
    gaps = cover["gaps"]
    expected_gaps = {(DIALOGUE, arm, "accepted_per_verification") for arm in DIALOGUE_ARMS}
    covered_gaps = {(g.get("case"), g.get("arm"), g.get("metric")) for g in gaps}
    known_omission = (len(gaps) == len(expected_gaps) and covered_gaps == expected_gaps
                      and all(g.get("reason") for g in gaps))
    require(cover["synthetic"] is False and cover["status"] == "observed"
            and records and (known_omission if dialogue else not gaps), "Complete observed chart and source rows")
    require(all((root / (stem + ext)).is_file() for ext in (".png", ".svg")), "Chart image coverage")
    links = f"[CSV]({stem}.csv) · [Coverage]({stem}.missing.json) · [SVG]({stem}.svg)"
    return f"**{label}** · {links}\n\n![{title} · {label}]({stem}.png)"


def observed_stat(row, metric):
    stat = row["stats"].get(metric)
    if row["presentation"] == "observed" and metric not in row["gaps"]:
        return stat
    return None


def interval(stat, scale=1, digits=2):
    if not stat:
        return "—"
    value = stat.get("estimate", stat["median"]) / scale
    if stat["ci95"] is None:
        return f"{value:,.{digits}f}"
    low, high = (v / scale for v in stat["ci95"])
    return f"{value:,.{digits}f} [{low:,.{digits}f}, {high:,.{digits}f}]"


def timing_table(series):
    selections = (
        ("individual", "code-10000-1024-x1", "10K × 1"),
        ("individual", "code-100000-1024-x1", "100K × 1"),
        ("pair", "code-50000-1024-x2", "50K × 2"),
        ("scale", "code-10000-1024-x8", "10K × 8"),
    )
    lines = []
    for key, case, label in selections:
        study = series[key]
        capacity = study["cases"][case]["context_capacity"]
        for visit in VISITS:
            for arm in study["cases"][case]["arms"]:
                row = study["results"][(case, arm, visit)]
                values = [observed_stat(row, metric) for metric in TIMING_FIELDS]
                if not any(values):
                    continue
                cells = [interval(stat, scale=1e9, digits=3) for stat in values]
                lines.append(f"| {label} | {capacity:,} | {VISITS[visit]} | {ARMS[arm]} | {len(row['runs'])} | "
                             + " | ".join(cells) + " |")
    if not lines:
        return "The audit tables retain the timing observations for these four workloads."
    return "\n".join([
        "| Input × lanes | Capacity per lane | Visit | Arm | Rounds | Request (s) | First token (s) | First output gap (s) | Generation (s) |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |", *lines,
    ])


def takeaways(series):
    def metric(study, case, arm, n, name):
        row = series[study]["results"][(case, arm, "first")]
        stat = observed_stat(row, name)
        require(stat is not None and stat["n"] == n, "First-visit sample behind report takeaway")
        return stat["median"]

    def request(case, n):
        return [
            (metric("individual", case, arm, n, "total_ns") / 1e9,
             metric("individual", case, arm, n, "generation_tps"))
            for arm in ("llama-mtp", "lwie-mtp")
        ]

    def rates(study, tokens, lanes, arm):
        return [metric(study, f"code-{tokens}-1024-x{k}", arm, 1, "generation_tps")
                for k in (1, lanes)]

    (stock_10s, stock_10t), (lwie_10s, lwie_10t) = request("code-10000-1024-x1", 8)
    (stock_110s, stock_110t), (lwie_110s, lwie_110t) = request("code-110000-1024-x1", 1)
    stock_pair_1, stock_pair_2 = rates("pair", 50_000, 2, "llama-mtp")
    lwie_pair_1, lwie_pair_2 = rates("pair", 50_000, 2, "lwie-mtp")
    stock_scale_1, stock_scale_8 = rates("scale", 10_000, 8, "llama-mtp")
    lwie_scale_1, lwie_scale_8 = rates("scale", 10_000, 8, "lwie-mtp")
    return [
        "## What the measurements show",
        "",
        "These results use the first visit of each loaded coding request with MTP enabled.",
        "",
        f"- **10K prompt, eight matched rounds.** The median single request took {stock_10s:.3f} s in "
        f"llama.cpp and {lwie_10s:.3f} s in LWIE. Median generation rates were {stock_10t:.3f} and "
        f"{lwie_10t:.3f} tokens/s, respectively. [Timings and intervals](#observed-timings) · "
        "[Generation rates](#single-request-generation)",
        f"- **110K prompt, one round.** The single request took {stock_110s:.3f} s in llama.cpp "
        f"and {lwie_110s:.3f} s in LWIE. Generation rates were {stock_110t:.3f} and {lwie_110t:.3f} "
        "tokens/s, respectively. [Generation rates](#single-request-generation) · "
        "[End-to-end throughput](#end-to-end-throughput)",
        f"- **Two concurrent 50K prompts, one round per lane count.** From one to two requests, "
        f"aggregate generation went from {stock_pair_1:.3f} to {stock_pair_2:.3f} tokens/s in llama.cpp "
        f"and from {lwie_pair_1:.3f} to {lwie_pair_2:.3f} tokens/s in LWIE. [Single vs. parallel](#single-vs-parallel)",
        f"- **Eight concurrent 10K prompts, one round per lane count.** From one to eight requests, "
        f"aggregate generation went from {stock_scale_1:.3f} to {stock_scale_8:.3f} tokens/s in llama.cpp "
        f"({stock_scale_8 / stock_scale_1:.2f}×) and from {lwie_scale_1:.3f} to {lwie_scale_8:.3f} "
        f"tokens/s in LWIE ({lwie_scale_8 / lwie_scale_1:.2f}×). [Scalability](#scalability)",
        "",
        "The separate 10K conversation workload diverged from the stock token reference. "
        "[Conversation parity diagnostic](#conversation-parity-diagnostic)",
        "",
    ]


def headline(points):
    # Prefer the largest runnable point for the first metric in this panel.
    if not points:
        return ""
    metric = points[0]["metric"]
    choices = [p for p in points if p["metric"] == metric]
    largest = max((int(p["input_tokens"]), int(p["concurrency"])) for p in choices)
    chosen = [p for p in choices if (int(p["input_tokens"]), int(p["concurrency"])) == largest]
    if metric == "accepted_per_verification":
        return ""
    values = " · ".join(
        f"{ARMS[p['arm']]} {interval(dict(median=float(p['value']), ci95=[float(p['low']), float(p['high'])] if p['low'] else None))}"
        for p in chosen
    )
    length, count = largest
    sample_info = "one observation per mode" if {p["n"] for p in chosen} == {"1"} else "eight matched rounds per mode"
    return (f"At {length:,} input IDs per lane and {count} {'lane' if count == 1 else 'lanes'}, "
            f"{chosen[0]['unit'].lower()} was {values} ({sample_info}).")


def draft_table(study, points):
    lines = []
    for point in points:
        row = study["results"][(point["case_id"], point["arm"], point["visit"])]
        counts = {k: sum(study["runs"][source["run"]]["counts"][k] for source in row["runs"])
                  for k in COUNT_FIELDS}
        proposed, accepted = counts["draft_tokens_proposed"], counts["draft_tokens_accepted"]
        require(counts["verification_steps"] > 0 and proposed > 0
                and proposed == accepted + counts["draft_tokens_rejected"]
                and math.isclose(accepted / counts["verification_steps"], float(point["value"])),
                "Reconciled draft counters for the published estimate")
        values = " | ".join(f"{counts[k]:,}" for k in COUNT_FIELDS)
        lines.append(f"| {point['x'].capitalize()} | {VISITS[point['visit']]} | {ARMS[point['arm']]} | "
                     f"{len(row['runs'])} | {values} | {accepted / proposed:.1%} |")
    if not lines:
        return ""
    return "\n".join([
        "| Input | Visit | Arm | Rounds | Verifications | Proposed | Accepted | Rejected | Corrections | Bonuses | Accepted / proposed |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *lines,
    ])


def assets(root, spec, panel, study_key, visit, catalog):
    if study_key == "individual":
        return f"data/results/figures/{visit}/{panel['output']}"
    entry = catalog.get((spec["number"], visit, panel["mode"]))
    expected = f"{study_key}/{visit}/{panel['output']}"
    require(entry is not None and entry["stem"] == expected, "Parallel panel path")
    path = "parallel-data/results/" + expected
    require(entry["status"] == read(root / (path + ".missing.json"))["status"],
            "Parallel panel coverage status")
    return path


def coverage_index(root, series):
    entries = read(root / "parallel-data/results/coverage.json")
    index = {(entry["figure"], entry["visit"], entry["mtp"]): entry for entry in entries}
    require(len(entries) == len(index) == 12 and index.keys() == {
        (figure, visit, mtp) for figure in PARALLEL for visit in VISITS for mtp in (False, True)
    }, "Complete matched parallel chart inventory")
    for (number, _, _), entry in index.items():
        key = "pair" if number in (2, 5) else "scale"
        require(entry["experiment_id"] == series[key]["experiment"]
                and entry["manifest_sha256"] == series[key]["manifest_sha256"]
                and entry["capacity"] == SHAPES[key].capacity, "Parallel chart capacity and scope")
    return index


def describe_dates(study):
    first, last = study["first_date"], study["last_date"]
    return first.isoformat() if first == last else f"{first.isoformat()} through {last.isoformat()}"


def overview(series, dialogue):
    head = series["individual"]["manifest"]
    lines = [
        "# LWIE v0.0.1 benchmark report",
        "",
        "**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report closes the v0.0.1 benchmark study. It compares "
        "loaded, greedy requests in the public LWIE Rust SDK and stock llama.cpp. The benchmark requires "
        "1,024 output tokens per lane. The protocol checks the generated IDs and decoded bytes against the "
        "matching stock reference. First use and native reset are reported separately.",
        "",
        "[Study and instruments](method.md) · [Reproduction commands](reproduce.md) · "
        "[Evidence and audit tables](#evidence-and-audit-tables) · "
        "[Issue #9](https://github.com/ddonofrio/lwie/issues/9)",
        "",
        *takeaways(series),
        "## Scope",
        "",
        f"The test host was a {head['hardware']['device']} with a 15-core Apple M5 Pro CPU, a "
        "16-core GPU, 24 GiB of unified memory, and macOS 27.2.1 (26B131). LWIE used Rust 1.100.1 "
        "and the Metal module. Stock llama.cpp used Apple Clang 21 and Metal. Each process loaded "
        "one target. Timings cover formatted IDs entering a ready model through generated output delivery. "
        "Model load is recorded separately. Results apply to these frozen inputs, capacities, builds and dispatch settings.",
        "",
        "| Study | Input and lanes | Capacity per lane | Scored dates (UTC) | Cells per visit | Recorded visits |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for key, name, inputs, capacity, cells in (
        ("individual", "Combined individual matrix", "10K–110K coding, 10K prose and interview", "131,072", 65),
        ("pair", "Capacity-matched pair", "50K × 1 or 2", "51,200", 8),
        ("scale", "Capacity-matched scaling", "10K × 1, 2, 4 or 8", "12,288", 16),
    ):
        study = series[key]
        completed = study["summary"]["attempts"]
        lines.append(f"| {name} | {inputs} | {capacity} | {describe_dates(study)} | {cells} | {completed:,} |")
    lines.extend([
        "",
        "The parent retained 228 visits, including 32 admission records, the original controls and eight "
        "matched rounds for 10K and 20K code. The short continuation added 82 visits in one matched round "
        "at 30K through 110K, including the earlier LWIE build at 100K and the 10K prose and interview "
        "MTP cases. The short ledger records 80 completed visits and two dialogue mismatches. "
        "The combined individual matrix contains 130 cells across first use and native reset. "
        "The two independent parallel studies contributed 48 visits in total, one matched round per workload. "
        "Each parallel study uses its own single-lane comparison at the same capacity.",
        "",
        "## Figures",
        "",
    ])
    for number, (anchor, heading, _) in FIGURES.items():
        lines.append(f"- [{number}. {heading}](#{anchor})")
    lines.extend([
        "",
        "## Observed timings",
        "",
        "All panels are descriptive. The 10K and 20K code results summarize eight matched rounds with "
        "95% paired bootstrap intervals. Cells with one round show a single observation for each mode and "
        "visit. An observed ratio compares those runs at the same workload and visit. Establishing a "
        "repeatable advantage requires more matched rounds. The original qualification decisions for the "
        "eight-round workloads remain in the audit tables. Time to first token uses the last of the first "
        "outputs in a batch.",
        "",
        "The table selects single requests at 10K and 100K from the individual study, two 50K requests "
        "from the pair study, and eight 10K requests from the scaling study. Capacity is the context "
        "reservation per lane in positions.",
        "",
        timing_table(series),
        "",
        "## Model and MTP",
        "",
        "The target is the Tesslate OmniCoder-9B Q8_0 GGUF and its tokenizer. MTP adds 15 Qwen3.5-9B prediction "
        "tensors from the Unsloth donor. Stock reads the combined GGUF. LWIE reads the original target plus the "
        "standalone head. The [weight identity record](../../omnicoder-mtp.md#what-was-verified) records the digests "
        "and the byte-for-byte match of all 427 target tensors and the 15 head tensors. Each full MTP step submits "
        "four proposals and the remaining budget sets the tail. Target corrections and bonus tokens are tracked separately "
        "from accepted proposals. Both engines use greedy target verification with lookup disabled.",
        "",
        "## Conversation parity diagnostic",
        "",
        "The 10K conversation workload diverged from the stock reference in both LWIE MTP visits. "
        "The first difference was at zero-based token index 770 and byte offset 3258, where stock "
        "emitted token 49813 and LWIE emitted token 29262. At that step, each MTP engine rejected its "
        "four proposals and emitted a token selected by its target verifier.",
        "",
        "A separate LWIE replay with MTP disabled reproduced the LWIE MTP output across all 1,024 IDs "
        "and all decoded bytes in each visit. This shows the difference from stock also occurs without "
        "drafting.",
        "",
        "An unscored probe reproduced each original greedy stream. With the same 10,000 prompt IDs "
        "and the same 770 preceding output IDs, the two candidate logits ranked in opposite order. "
        f"Stock favored token 49813 by {dialogue[0]:.8f} logit units, and LWIE favored token 29262 "
        f"by {dialogue[1]:.8f}. Each engine reproduced its score bits on first use and after reset. "
        "The probe locates the difference at the candidate scores. The layer or operation that produced "
        "the score difference remains unresolved.",
        "",
        "The report keeps "
        "both engines' dialogue visits as parity evidence and withholds their performance and MTP acceptance "
        f"comparisons. [Replay and trace references]({DIALOGUE_REPLAY}) · "
        f"[Original short ledger](data/evidence/{CHILD}/runs.jsonl.gz)",
        "",
    ])
    return lines


def figure_sections(root, series, coverage):
    lines = []
    for number, (spec, views) in figure_catalog().items():
        _, heading, explanation = FIGURES[number]
        study_key = "pair" if number in (2, 5) else "scale" if number == 7 else "individual"
        study = series[study_key]
        lines.extend([f"## {heading}", "", f"**Figure {number}.** {explanation}", ""])
        figure_points = []
        for visit, visit_label in VISITS.items():
            lines.extend([f"<details{' open' if visit == 'first' else ''}>",
                          f"<summary>{visit_label}</summary>", ""])
            for view in views:
                stem = assets(root, spec, view, study_key, visit, coverage)
                with (root / (stem + ".csv")).open(newline="", encoding="utf-8") as file:
                    records = list(csv.DictReader(file))
                seen = set()
                for point in records:
                    require(spec["subset"] in study["cases"][point["case_id"]]["subsets"],
                            "Point belongs to the figure's workload subset")
                    verify_point(point, study, visit, view["mode"], spec["metrics"])
                    cell = (point["case_id"], point["arm"], point["metric"])
                    require(cell not in seen, "Repeated point in panel")
                    seen.add(cell)
                figure_points.extend(records)
                label = "MTP on" if view["mode"] is True else "MTP off" if view["mode"] is False else heading
                lines.extend([format_panel(root, stem, label, f"Figure {number} · {visit_label}",
                                           records, dialogue=number == 10), ""])
                finding = headline(records)
                if finding:
                    lines.extend([finding, ""])
            lines.extend(["</details>", ""])
        if number == 10:
            table = draft_table(study, figure_points)
            if table:
                lines.extend([
                    "Counts pool the source visits per arm and content. The rounds column gives each sample count. "
                    "Conversation belongs to the [parity diagnostic](#conversation-parity-diagnostic).",
                    "", table, "",
                ])
    return lines


def sources(series):
    lines = [
        "## Evidence and audit tables",
        "",
        "Each published point’s CSV identifies its source experiment, manifest and run IDs. The summaries retain "
        "per-arm sample counts, available intervals, paired effects and original qualification decisions. "
        "The ledgers retain control, warm-up, scored and unsupported visits. The checksummed evidence volumes "
        "supply the raw output, observations and individual lane clocks named by the ledgers.",
        "",
        "| Study | Manifest | Full ledger | Summary |",
        "| --- | --- | --- | --- |",
    ]
    for key, label, name in (
        ("individual", "Original individual schedule", PARENT),
        ("individual", "Short individual continuation", CHILD),
        ("pair", "50K pair", SHAPES["pair"].name),
        ("scale", "10K scaling", SHAPES["scale"].name),
    ):
        group = series[key]
        path = f"{group['evidence']}/{name}"
        lines.append(f"| {label} | [Manifest]({path}/experiment.json) | [Ledger]({path}/runs.jsonl.gz) | "
                     f"[Summary]({group['summary_path']}) |")
    lines.extend([
        "",
        "- [Original matrix cell table](data/results/cells.csv) and [figure index](data/results/index.md)",
        "- [Parallel chart coverage inventory](parallel-data/results/coverage.json)",
        "- [Original evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)",
        "- [Parallel evidence volumes](parallel-data/evidence/volumes.json) and [checksums](parallel-data/SHA256SUMS)",
        "- [Pilot records](data/results/pilot/pilot-10k.csv) and [paired default qualification](data/results/qualification/summary.json)",
        f"- [Conversation parity replay]({DIALOGUE_REPLAY})",
        "- [Timing definitions and limits](method.md#timing-definitions) and [offline and native commands](reproduce.md)",
        "",
    ])
    return lines


def archived(evidence, names):
    remaining = set(names)
    found = {}
    for volume in read(evidence / "volumes.json")["volumes"]:
        with tarfile.open(evidence / volume["name"], "r|xz") as archive:
            for entry in archive:
                if entry.name in remaining:
                    require(entry.isfile() and entry.size < 2**20, "Regular provenance record")
                    with archive.extractfile(entry) as record:
                        found[entry.name] = record.read()
                    remaining.remove(entry.name)
                    if not remaining:
                        return found
    require(not remaining, "Archived completion and parent provenance")
    return found


def verify_completion(root, series):
    original = archived(root / "data/evidence", {"parent-cut.json", "short-complete.json", "short-plan.json"})
    names = {"parent.json", "parent-cut.json"} | {
        f"{key}/{name}" for key in SHAPES for name in ("campaign-complete.json", "preflight/plan.json")
    } | {f"experiments/{shape.name}/short-plan.json" for shape in SHAPES.values()}
    children = archived(root / "parallel-data/evidence", names)
    primary = series["individual"]
    main_manifest = primary["manifest"]
    parent, child = (primary["summary"]["ledgers"][name] for name in (PARENT, CHILD))
    cut = parse(original["parent-cut.json"])
    cut_sha = hashlib.sha256(original["parent-cut.json"]).hexdigest()
    require(hashlib.sha256(children["parent.json"]).hexdigest() == parent["manifest_sha256"]
            and children["parent-cut.json"] == original["parent-cut.json"]
            and cut["scope"] == SCOPE and cut["manifest"] == parent["manifest_sha256"]
            and cut["ledger_sha256"] == parent["ledger_sha256"] and cut["visits"] == parent["attempts"],
            "Exact archived parent cut and ledger")
    plan_bytes = original["short-plan.json"]
    short_plan = parse(plan_bytes)
    complete = parse(original["short-complete.json"])
    expected = scoped_events(primary["manifests"][CHILD], CHILD)
    require(short_plan["scope"] == SCOPE and short_plan["parent_cut_sha256"] == cut_sha
            and short_plan["manifest"] == complete["manifest"] == child["manifest_sha256"]
            and short_plan["visits"] == complete["visits"] == child["attempts"]
            and short_plan["processes"] == complete["processes"] == 41
            and {e["trial_id"]: e for e in short_plan["events"]} == expected
            and len(short_plan["events"]) == len(expected)
            and complete["plan_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
            and complete["ledger_sha256"] == child["ledger_sha256"]
            and complete["statuses"] == {"completed": 80, "mismatch": 2}
            and complete["excluded"] == 0, "Completed short continuation with recorded parity outcomes")
    for key, shape in SHAPES.items():
        study = series[key]
        complete = parse(children[f"{key}/campaign-complete.json"])
        preflight = parse(children[f"{key}/preflight/plan.json"])
        event_bytes = children[f"experiments/{shape.name}/short-plan.json"]
        event_plan = parse(event_bytes)
        manifest = study["manifest"]
        require(preflight["parent_sha256"] == parent["manifest_sha256"]
                and preflight["parent_cut_sha256"] == event_plan["parent_cut_sha256"] == cut_sha
                and preflight["capacity"] == shape.capacity
                and manifest["model"]["gguf"]["sha256"] == main_manifest["model"]["gguf"]["sha256"]
                and all(manifest[k] == main_manifest[k] for k in ("generation", "configuration", "environment"))
                and all(v == main_manifest["hardware"][k] for k, v in manifest["hardware"].items()
                        if k != "limits"), "Parallel capacity, host, settings and parent lineage")
        require(event_plan["scope"] == complete["scope"] == SCOPE
                and event_plan["manifest_sha256"] == complete["manifest"] == study["manifest_sha256"]
                and event_plan["events"] == list(scoped_events(manifest, shape.name).values())
                and complete["short_plan_sha256"] == hashlib.sha256(event_bytes).hexdigest()
                and complete["visits"] == study["summary"]["scheduled"], "Completed descriptive parallel series")


def generate(root):
    for package in ("data", "parallel-data"):
        folder = root / package
        require((folder / "SHA256SUMS").is_file()
                and checksums(folder) == (folder / "SHA256SUMS").read_text(),
                f"Validated release checksums for {package}")
    require(read(root / "data/evidence/release.json")
            == dict(version=2, experiments=[PARENT + "-pilot", PARENT, CHILD], scope=SCOPE), "Complete measured v2 release")
    require(read(root / "parallel-data/evidence/release.json")
            == dict(version=1, scope=SCOPE, parent=PARENT, experiments=[shape.name for shape in SHAPES.values()]),
            "Complete parallel release")
    dialogue = dialogue_margins(read(root / DIALOGUE_REPLAY))
    individual = load_series(root, "individual")
    series = {"individual": individual}
    series.update({key: load_series(root, key) for key in SHAPES})
    verify_completion(root, series)
    coverage = coverage_index(root, series)
    return "\n".join([*overview(series, dialogue), *figure_sections(root, series, coverage), *sources(series)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    root = args.series.resolve()
    text = generate(root)
    destination = args.output or root / "report.md"
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
                            delete=False) as handle:
        temp = Path(handle.name)
        handle.write(text)
    try:
        os.chmod(temp, 0o644)
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

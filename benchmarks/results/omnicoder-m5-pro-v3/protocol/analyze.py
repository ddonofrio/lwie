"""Join the measured ledgers with the published v0.0.1 values. Build the summary, tables and figures."""

import csv
from types import SimpleNamespace

from study import (BASE, CANDIDATE, CONTROL_LIMITS, CONTROLS, PAST, ROUNDS, SERVED, STOCK, STUDIES,
                   VISITS, groups)
from tools.aggregate import source_key, summarize
from tools.metrics import require
from tools.plot import AXES, axis, point, render
from tools.validate import HOME, digest, read, validate, write

PUBLISHED = {
    "individual": ("data", "m5-omnicoder-v2", "results/summary.json"),
    "pair": ("parallel-data", "m5-omnicoder-v2-parallel-51200", "results/pair/summary.json"),
    "scale": ("parallel-data", "m5-omnicoder-v2-scaling-12288", "results/scale/summary.json"),
}
# The published LWIE arms are v0.0.1 here.
ARMS = {"llama": STOCK, "llama-mtp": STOCK + "-mtp", "lwie": PAST, "lwie-mtp": PAST + "-mtp"}
FIGURE_STUDY = {"sweep": "individual", "mtp": "individual", "history": "individual",
                "parallel": "pair", "scaling": "scale"}
WITHDRAWN = 9
LONG = "code-100000-1024-x1"
METRICS = ("prefill_ns", "prefill_tps", "ttft_ns", "first_interval_ns", "generation_ns", "generation_tps",
           "total_ns", "requests_hour", "speedup", "generation_peak_bytes", "gpu_allocated_bytes",
           "tokens_per_gib", "metal_gib", "accepted_per_verification", "occupied_at_first")
DRAFTS = ("verification_steps", "draft_tokens_proposed", "draft_tokens_accepted",
          "draft_tokens_rejected", "fallback_tokens", "bonus_tokens")
CHECKED = ("total_ns", "prefill_tps", "generation_tps")
COMPARED = (
    ("prefill", "Prefill", "sweep", "prefill_tps"),
    ("generation", "Generation", "sweep", "generation_tps"),
    ("request", "Completed requests per hour", "sweep", "requests_hour"),
    ("memory", "Metal memory", "sweep", "metal_gib"),
    ("concurrency", "Concurrent generation", "scaling", "generation_tps"),
)
UNITS = {"metal_gib": ["Metal allocation / 2^30", "Metal allocation (GiB)"]}


# Measured rounds ------------------------------------------------------------

def usable(row):
    return row["status"] in ("completed", "mismatch") and not row["excluded"]


def complete_rounds(members, case_id, indexed):
    """The first rounds in which every arm finished both visits on a quiet host."""
    found = []
    for i in sorted({key[3] for key in indexed if key[1] == case_id}):
        rows = [indexed.get((owner, case_id, arm, i, v)) for owner, arm in members for v in VISITS]
        if all(row is not None and usable(row) for row in rows):
            found.append(i)
    return found[:ROUNDS]


def measured(bundles, records):
    indexed = {(k, r["case_id"], r["engine"], r["iteration"], r["visit"]): r
               for k, rows in records.items() for r in rows}
    out = []
    for study, case_id, members in groups():
        rounds = complete_rounds(members, case_id, indexed)
        for visit in VISITS:
            for owner, arm in members:
                own = [indexed[owner, case_id, arm, i, visit] for i in rounds]
                wrong = [r for r in own if r["status"] == "mismatch"]
                row = dict(source="measured", study=study, owner=owner, case_id=case_id, arm=arm, visit=visit,
                           rounds=rounds, experiment_id=STUDIES[owner], manifest_sha256=bundles[owner].sha,
                           runs=[source_key(r) for r in own], stats={}, drafts=None, issues=[],
                           diagnostic=[dict(source_key(r), first_mismatch=r["validation"]["first_mismatch"])
                                       for r in wrong])
                if len(rounds) < ROUNDS:
                    row["issues"].append(f"{len(rounds)} of {ROUNDS} rounds completed")
                if wrong:
                    row["issues"].append("Output differs from the stock reference")
                elif own:
                    stats, _ = summarize(own, [], [], bundles[owner].p["noise_budget_ns"])
                    row["stats"] = {k: stats[k] for k in METRICS if k in stats}
                    if arm.endswith("-mtp"):
                        row["drafts"] = {f: sum(q["mtp"][f] for r in own for q in r["requests"]) for f in DRAFTS}
                out.append(row)
    return out


# Published values -----------------------------------------------------------

def published_bundle(package, name, figures):
    path = BASE / package / "evidence" / name / "experiment.json"
    m = read(path)
    return SimpleNamespace(m=m, sha=digest(path), cases={c["case_id"]: c for c in m["cases"]}, figures=figures)


def published(figures):
    """Rows of the v0.0.1 release, unchanged. Its checksum list protects the source files."""
    sums = {}
    for package in ("data", "parallel-data"):
        for line in (BASE / package / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            sums[package, name] = sha
    out, bundles = [], {}
    for study, (package, name, summary_name) in PUBLISHED.items():
        for part in (summary_name, f"evidence/{name}/experiment.json"):
            require(digest(BASE / package / part) == sums[package, part], "Published v0.0.1 release")
        bundles[study] = published_bundle(package, name, figures)
        for r in read(BASE / package / summary_name)["results"]:
            if r["engine"] not in ARMS or not r["stats"]:
                continue
            out.append(dict(source="published", study=study, owner=study, case_id=r["case_id"],
                            arm=ARMS[r["engine"]], visit=r["visit"], rounds=[], runs=r["runs"],
                            experiment_id=r["experiment_id"], manifest_sha256=r["manifest_sha256"],
                            stats={k: r["stats"][k] for k in METRICS if k in r["stats"]},
                            drafts=None, issues=[], diagnostic=[]))
    return out, bundles


# Summary --------------------------------------------------------------------

def middle(row, metric):
    stat = (row or {}).get("stats", {}).get(metric)
    return stat and stat.get("estimate", stat["median"])


def controls(rows, past):
    """Compare each control point with its published value under the frozen limits."""
    out = []
    for r in rows:
        if r["arm"].removesuffix("-mtp") != PAST:
            continue
        old = past[r["study"], r["case_id"], r["arm"], r["visit"]]
        limit = CONTROL_LIMITS[r["arm"].endswith("-mtp")]
        for metric in CHECKED:
            new, was = middle(r, metric), middle(old, metric)
            change = new / was - 1 if new else None
            out.append(dict(study=r["study"], case_id=r["case_id"], arm=r["arm"], visit=r["visit"], metric=metric,
                            n=len(r["runs"]), published=was, measured=new, change=change, limit=limit,
                            passed=change is not None and abs(change) <= limit))
    expected = sum(map(len, CONTROLS.values())) * 2 * len(VISITS) * len(CHECKED)
    require(len(out) == expected, "Every control point")
    return out


def finish(rows, past):
    """Add the metrics that rest on the published stock request time or on Metal memory."""
    for r in rows:
        stats = r["stats"]
        memory = stats.get("gpu_allocated_bytes")
        if memory and memory["median"]:
            stats["metal_gib"] = {k: v / 2**30 if k in ("median", "minimum", "maximum") else v
                                  for k, v in memory.items()}
        stock = middle(past.get((r["study"], r["case_id"], STOCK, r["visit"])), "total_ns")
        if r["source"] == "measured" and stock and "total_ns" in stats:
            t = stats["total_ns"]
            stats["speedup"] = dict(n=t["n"], median=stock / t["median"], minimum=stock / t["maximum"],
                                    maximum=stock / t["minimum"], ci95=None)


def summarize_all(bundles, figures):
    records = {k: validate(b) for k, b in bundles.items()}
    rows = measured(bundles, records)
    old, shims = published(figures)
    past = {(r["study"], r["case_id"], r["arm"], r["visit"]): r for r in old}
    finish(rows + old, past)
    checks = controls(rows, past)
    engines = bundles["individual"].m["engines"]
    summary = dict(
        schema_version=1, rounds=ROUNDS, synthetic=any(b.m["synthetic"] for b in bundles.values()),
        dates=sorted({r["started_at"][:10] for rs in records.values() for r in rs}),
        published_dates=["2026-12-21"], controls=checks, machine_unchanged=all(c["passed"] for c in checks),
        studies={k: dict(experiment_id=b.m["experiment_id"], manifest_sha256=b.sha,
                         ledger_sha256=digest(b.root / "runs.jsonl"), visits=len(records[k]),
                         excluded=sum(r["excluded"] for r in records[k]),
                         statuses={s: sum(r["status"] == s for r in records[k])
                                   for s in sorted({r["status"] for r in records[k]})})
                 for k, b in bundles.items()},
        versions={arm: engines[arm]["version"] for arm in (STOCK, CANDIDATE, PAST)},
        revisions={arm: engines[arm]["commit"] for arm in (STOCK, CANDIDATE, PAST)},
        results=rows + old)
    return summary, dict(bundles, **{"published-" + k: v for k, v in shims.items()})


class Index:
    """Values by study, case, arm and visit. Measured control points stay out of the comparisons."""

    def __init__(self, summary):
        self.summary = summary
        self.rows = {(r["study"], r["case_id"], r["arm"], r["visit"]): r for r in summary["results"]
                     if r["source"] == "published" or r["arm"].removesuffix("-mtp") != PAST}

    def row(self, study, case_id, arm, visit="first"):
        return self.rows.get((study, case_id, arm, visit))

    def value(self, study, case_id, arm, metric, visit="first"):
        return middle(self.row(study, case_id, arm, visit), metric)

    def change(self, study, case_id, new, old, metric, visit="first"):
        a, b = (self.value(study, case_id, arm, metric, visit) for arm in (new, old))
        return a / b - 1 if a and b else None


def label(summary, arm):
    base = arm.removesuffix("-mtp")
    if base == STOCK:
        return "llama.cpp" + (" · MTP" if arm != base else "")
    version = summary["versions"][PAST if base == PAST else CANDIDATE]
    return f"LWIE {version}" + (" · default load" if base == SERVED else " · MTP" if arm != base else "")


# Figures --------------------------------------------------------------------

def panels(definition):
    """Every published panel in the order and split of v0.0.1, then the comparison with it."""
    out = []

    def modes(base, title, output, left, right):
        for name, suffix in (("off", ""), ("on", "-mtp")):
            out.append(dict(base, title=f"{title} · MTP {name}", output=f"{output}-mtp-{name}", mode=name,
                            arms=(left + suffix, right + suffix)))

    for spec in definition["figures"]:
        if spec["number"] == WITHDRAWN:
            continue
        if spec["subset"] == "mtp":
            out.append(dict(spec, mode=None, arms=(STOCK + "-mtp", CANDIDATE + "-mtp")))
        elif spec["subset"] == "history":
            out.append(dict(spec, mode=None, arms=(PAST, CANDIDATE), axis="Version"))
        else:
            modes(spec, spec["title"], spec["output"], STOCK, CANDIDATE)
    for key, title, subset, metric in COMPARED:
        modes(dict(number=None, subset=subset, metrics=[metric],
                   axis="Input tokens (K)" if subset == "sweep" else "Concurrent requests × 10K"),
              f"{title}, compared with v0.0.1", f"compare-{key}", PAST, CANDIDATE)
    for key, title, metric in (("generation", "Generation", "generation_tps"),
                               ("request", "Completed requests per hour", "requests_hour")):
        out.append(dict(number=None, title=f"{title}, ordinary load of each version", subset="sweep",
                        metrics=[metric], axis="Input tokens (K)", output=f"compare-default-{key}", mode=None,
                        arms=(PAST, SERVED)))
    return out


def panel_records(bundles, index, spec, visit):
    study = FIGURE_STUDY[spec["subset"]]
    summary = index.summary
    records, gaps = [], []
    for (owner, case_id, arm, seen), r in index.rows.items():
        if owner != study or seen != visit or arm not in spec["arms"]:
            continue
        b = bundles[r["owner"] if r["source"] == "measured" else "published-" + study]
        case = b.cases[case_id]
        name = arm if r["source"] == "measured" else next(k for k, v in ARMS.items() if v == arm)
        if spec["subset"] not in case["subsets"] or (spec["subset"] != "mtp" and case["content_class"] != "code"):
            continue
        x = f"LWIE {summary['versions'][arm]}" if spec["subset"] == "history" else axis(case, spec["subset"])
        for metric in spec["metrics"]:
            stat = r["stats"].get(metric)
            if r["issues"]:
                gaps.append(dict(case=case_id, arm=arm, x=x, metric=metric, reason=" | ".join(r["issues"])))
            if stat is None:
                continue
            borrowed = "generation_tps" if metric in UNITS else metric
            q = point(b, dict(r, engine=name, controls=[], stats=dict(r["stats"], **{borrowed: stat})), x, borrowed)
            base = arm.removesuffix("-mtp")
            q.update(metric=metric, arm=arm, label=label(summary, arm), experiment=r["experiment_id"],
                     manifest_sha256=r["manifest_sha256"], low=None, high=None,
                     color={STOCK: "#006a96", PAST: "#1b9e77"}.get(base, "#b74b09"),
                     unit=UNITS[metric][1] if metric in UNITS else q["unit"])
            if stat["n"] > 1 and metric != "accepted_per_verification":
                q.update(low=stat["minimum"], high=stat["maximum"])
            records.append(q)
    return records, gaps


def sample_note(summary, records):
    parts = []
    for name, chosen in (("measured", False), ("published", True)):
        sizes = sorted({r["n"] for r in records if (r["experiment"] not in STUDIES.values()) == chosen})
        if sizes:
            when = " to ".join(dict.fromkeys((d := summary["published_dates" if chosen else "dates"])[:1] + d[-1:]))
            arms = "/".join(sorted({r["label"].split(" · ")[0] for r in records
                                    if (r["experiment"] not in STUDIES.values()) == chosen}))
            parts.append(f"{arms} n = {' or '.join(map(str, sizes))}, {when}")
    return "  ·  ".join(parts)


def figures(bundles, summary, out):
    definition = read(HOME / "schemas/figures-v1.json")
    index = Index(summary)
    units = dict(definition["definitions"], **UNITS)
    order = [STOCK, STOCK + "-mtp", PAST, PAST + "-mtp", CANDIDATE, CANDIDATE + "-mtp", SERVED]
    for visit in VISITS:
        for spec in panels(definition):
            records, gaps = panel_records(bundles, index, spec, visit)
            require(records, f"Points for {spec['output']}")
            note = sample_note(summary, records)
            if spec["subset"] == "history":
                records.sort(key=lambda r: r["revision_utc"])
                labels = list(dict.fromkeys(r["x"] for r in records))
            else:
                seen = {r["x"] for r in records}
                labels = [x for x in AXES[spec["subset"]] if spec["subset"] != "mtp" or x in seen]
            render(dict(spec, axis=f"{spec['axis']}\n{note}"), units, order, out / visit, records, gaps, labels,
                   summary["synthetic"], "standard")
            write(out / visit / (spec["output"] + ".missing.json"),
                  dict(status="incomplete" if gaps else "observed", gaps=gaps, synthetic=summary["synthetic"],
                       samples=note, whiskers="Smallest and largest observation"))


def cells(summary, path):
    """Every arm and visit in one flat table."""
    parts = ("median", "minimum", "maximum")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source", "study", "case_id", "arm", "visit", "samples",
                         *(f"{m}_{s}" for m in METRICS for s in parts), "issues", "experiment", "runs"])
        for r in summary["results"]:
            stats = [r["stats"].get(m, {}).get(s) for m in METRICS for s in parts]
            writer.writerow([r["source"], r["study"], r["case_id"], r["arm"], r["visit"], len(r["runs"]),
                             *("" if v is None else v for v in stats), " | ".join(r["issues"]),
                             r["experiment_id"], " ".join(x["run"] for x in r["runs"])])


def generate(bundles, out):
    out.mkdir(parents=True)
    summary, sources = summarize_all(bundles, read(HOME / "schemas/figures-v1.json"))
    write(out / "summary.json", summary)
    cells(summary, out / "cells.csv")
    figures(sources, summary, out / "figures")
    return summary

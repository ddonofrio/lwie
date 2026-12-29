"""Evidence to paired statistics. Keep every attempt and all qualification reasons."""

import random
from collections import Counter
from statistics import median

from tools.artifacts import checksum, digest, write
from tools.metrics import compare, derive, require
from tools.validate import HOME, validate


def draws(n, size, seed):
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(size)] if n >= 2 else []


def describe(values, samples, stat=median):
    if not values:
        return dict(n=0, median=None, minimum=None, maximum=None, ci95=None)
    ci = None
    if len(values) >= 2 and samples:
        boot = sorted(stat([values[i] for i in d]) for d in samples)
        ci = [boot[round(q * (len(boot) - 1))] for q in (0.025, 0.975)]
    return dict(
        n=len(values),
        median=stat(values),
        minimum=min(values),
        maximum=max(values),
        ci95=ci,
    )


def span(xs):
    return max(xs) - min(xs)


def comparison(a, b, budget):
    require(len(a) == len(b) > 0, "Paired values")
    savings = [x - y for x, y in zip(a, b)]
    center = median(savings)
    noise = max(span(a), span(b), max(abs(v - center) for v in savings))
    direction = all(v * center > 0 for v in savings)
    precise = len(a) > 1 and direction and noise <= budget and 5 * noise <= abs(center)
    return dict(
        decision=("confirmed" if center > 0 else "rejected")
        if precise
        else "inconclusive",
        saving=center,
        differences=savings,
        noise=noise,
        limit=budget,
    )


def matched(rows, arms, n):
    groups = {}
    for row in rows:
        k = row["iteration"]
        arm = row["engine"]
        group = groups.setdefault(k, {})
        require(
            arm in arms
            and arm not in group
            and 1 <= k <= n
            and not row["excluded"]
            and row["status"] == "completed",
            "Incomplete or duplicate pair",
        )
        group[arm] = row
    require(
        len(groups) == n
        and all(
            set(g) == set(arms) and len({x["pair_id"] for x in g.values()}) == 1
            for g in groups.values()
        ),
        "Incomplete or incompatible pair",
    )
    return [groups[i] for i in range(1, n + 1)]


def controls(b, c, rows, visit):
    p = b.p
    check = [r for r in rows if r["visit"] == visit and r["phase"] == "default-check"]
    if p["default_check"] and (
        len(check) != 2
        or any(r["status"] != "completed" or r["excluded"] for r in check)
    ):
        return "Default and explicit dispatch check pending"
    case = [r for r in rows if r["visit"] == visit and r["case_id"] == c["case_id"]]
    aa = [r for r in case if r["phase"] == "aa"]
    if len(aa) != 8 * p["aa_blocks"] or any(
        r["status"] != "completed" or r["excluded"] for r in aa
    ):
        return "A/A calibration incomplete"
    for metric in ("total_ns", "prefill_ns", "generation_ns", "ttft_ns"):
        values = [derive(r)[metric] for r in aa]
        if all(v is None for v in values):
            continue
        if None in values or span(values) > p["noise_budget_ns"]:
            return "A/A noise exceeds budget for " + metric
    return None


def metric_source(r):
    d = derive(r)
    d.update({k: r[k] for k in ("load_ns", "reset_ns")})
    d.update({k: v for k, v in r["memory"].items() if k.endswith("_bytes")})
    d["occupied_at_first"] = max(x["occupied_at_first"] for x in r["requests"])
    return d


def summarize(rows, ref_rows, samples, budget):
    values = [metric_source(r) for r in rows]
    controls = [metric_source(r) for r in ref_rows]
    if controls:
        for v, r in zip(values, controls):
            v.update(compare(r["total_ns"], v["total_ns"]))
    stats = {}
    for field in values[0] if values else []:
        series = [v[field] for v in values]
        if None in series:
            continue
        if field in ("accepted_per_verification", "acceptance_fraction"):
            key = (
                "verification_steps"
                if field == "accepted_per_verification"
                else "draft_tokens_proposed"
            )
            totals = [
                (
                    sum(x["mtp"]["draft_tokens_accepted"] for x in r["requests"]),
                    sum(x["mtp"][key] for x in r["requests"]),
                )
                for r in rows
            ]

            def ratio(items):
                return sum(a for a, n in items) / sum(n for a, n in items)

            stat = describe(series, [])
            stat.update(
                estimate=ratio(totals), ci95=describe(totals, samples, ratio)["ci95"]
            )
        else:
            stat = describe(series, samples)
        stats[field] = stat
    comparisons = {}
    if controls:
        for field in (
            "total_ns",
            "generation_ns",
            "ttft_ns",
            "first_interval_ns",
            "prefill_ns",
        ):
            a = [v[field] for v in controls]
            z = [v[field] for v in values]
            if None in a or None in z:
                continue
            summary = comparison(a, z, budget)
            summary["paired"] = describe(summary["differences"], samples)
            comparisons[field] = summary
    return stats, comparisons


def source_key(r):
    return dict(
        experiment=r["experiment_id"],
        run=r["run_id"],
        pair=r["pair_id"],
        trial=r["trial_id"],
    )


def cohort(b, c, visit):
    m = b.m
    # Paths and build identifiers may differ between otherwise identical revisions.
    data = {
        k: m[k]
        for k in (
            "hardware",
            "environment",
            "scope",
            "configuration",
            "generation",
            "synthetic",
        )
    }
    data["model"] = dict(m["model"], gguf=m["model"]["gguf"]["sha256"])
    data["protocol"] = {
        k: v
        for k, v in b.p.items()
        if k not in ("history_case", "default_check", "declared_differences")
    }
    data.update(
        {
            k: c[k]
            for k in (
                "comparison_group",
                "output_tokens",
                "context_capacity",
                "decoding",
            )
        }
    )
    data.update(visit=visit, figures=m["figures"]["sha256"], validation=m["validation"])
    return checksum(data)


def cell(b, c, k, visit, rows):
    m = b.m
    p = b.p
    e = m["engines"][k]
    supporters = [
        a for a in c["arms"] if c["case_id"] not in m["engines"][a]["unsupported"]
    ]
    local = [
        r
        for r in rows
        if r["case_id"] == c["case_id"]
        and r["visit"] == visit
        and r["engine"] in supporters
    ]
    ref = (
        m["baseline"]
        if m["baseline"] in supporters
        else (supporters[0] if supporters else None)
    )
    reason = e["unsupported"].get(c["case_id"])
    control = controls(b, c, rows, visit) if not reason else None
    reason = reason or control
    measures = [r for r in local if r["phase"] == "measure"]
    own = [
        r
        for r in measures
        if r["engine"] == k and r["status"] == "completed" and not r["excluded"]
    ]
    reference = []
    if not reason:
        try:
            matched(
                [r for r in local if r["phase"] == "warmup"], supporters, p["warmups"]
            )
            pairs = matched(measures, supporters, p["repetitions"])
            own = [g[k] for g in pairs]
            reference = [g[ref] for g in pairs]
        except ValueError as ex:
            reason = str(ex)
    if len(supporters) < 2:
        reason = reason or "Matched control unavailable"
    boot = (
        draws(len(own), p["bootstrap_samples"], p["bootstrap_seed"])
        if reference
        else []
    )
    stats, diffs = summarize(own, reference, boot, p["noise_budget_ns"])
    gaps = {}
    for field in b.figures["definitions"]:
        if reason or not reference:
            gaps[field] = reason or "Exploratory observations"
        elif field not in stats:
            gaps[field] = "Required measurement unavailable"
        elif field == "speedup" and ref != b.figures["reference_arm"]:
            gaps[field] = "Reference arm unavailable"
        elif field == "accepted_per_verification":
            if not e["mtp"] or e["draft_depth"] != 4:
                gaps[field] = "Requires MTP with four draft tokens"
        elif k != ref:
            metric = {
                "prefill_tps": "prefill_ns",
                "through_first_tps": "ttft_ns",
                "requests_hour": "total_ns",
                "speedup": "total_ns",
            }.get(field, "generation_ns")
            if diffs.get(metric, {}).get("decision", "inconclusive") == "inconclusive":
                gaps[field] = "Inconclusive paired precision for " + metric
    energy_keys = (
        "measurement_scope",
        "method",
        "measurement_source",
        "basis",
        "sampling_interval_ns",
        "idle_procedure",
    )

    def power(row):
        return tuple((row["energy"]["generation"] or {}).get(i) for i in energy_keys)

    if len({power(x) for x in own + reference}) > 1:
        gaps["tokens_per_joule"] = "Energy methods or domains differ"
    if (
        len({(x["memory"]["method"], x["memory"]["scope"]) for x in own + reference})
        > 1
    ):
        gaps["tokens_per_gib"] = "RSS methods differ"
    if e["mtp"] and e["draft_depth"] != 4:
        gaps.update(
            dict.fromkeys(b.figures["definitions"], "Standard MTP depth is four")
        )
    if ref != b.figures["reference_arm"]:
        stats.pop("speedup", None)
    base = dict(
        case_id=c["case_id"],
        engine=k,
        visit=visit,
        cohort=cohort(b, c, visit),
        reference=ref,
        stats=stats,
        comparisons=diffs,
        decision="rejected"
        if any(r["status"] == "mismatch" for r in local)
        else (
            "exploratory"
            if reason and own
            else "inconclusive"
            if reason
            else "control"
            if k == ref
            else diffs["total_ns"]["decision"]
        ),
        gaps=gaps,
        runs=[source_key(r) for r in own],
        controls=[source_key(r) for r in reference],
        methods=dict(
            energy=power(own[0]) if own else None,
            rss=own[0]["memory"]["method"] if own else None,
        ),
        issues=sorted(
            {
                x
                for r in local
                if r["engine"] == k
                for x in [r["error"], *r["missing_reasons"].values()]
                if x
            }
        ),
    )
    return base


def campaign(b):
    rows = validate(b)
    m = b.m
    results = [
        cell(b, c, a, v, rows)
        for c in m["cases"]
        for v in b.p["visits"]
        for a in c["arms"]
    ]
    sources = {
        str(f.relative_to(HOME)): digest(f)
        for glob in ("schemas/*.json", "tools/*.py", "benchmark.py", "requirements.txt")
        for f in HOME.glob(glob)
    }
    return dict(
        schema_version=1,
        aggregation_version=1,
        plot_version=b.figures["version"],
        source_digests=sources,
        experiment_id=m["experiment_id"],
        manifest_sha256=b.sha,
        synthetic=m["synthetic"],
        commands={k: e["command"] for k, e in m["engines"].items()},
        review_link=m["review_link"],
        evidence="evidence/",
        attempts=len(rows),
        scheduled=2 * len(b.events),
        statuses=Counter(r["status"] for r in rows),
        exclusions=[
            dict(source_key(r), rule=r["exclusion_reason"])
            for r in rows
            if r["excluded"]
        ],
        limitations=sorted(
            {g for x in results for g in [*x["gaps"].values(), *x["issues"]]}
        ),
        ledger_sha256=digest(b.root / "runs.jsonl") if rows else None,
        decisions_sha256=digest(b.root / "decisions.jsonl")
        if (b.root / "decisions.jsonl").exists()
        else None,
        decisions=Counter(x["decision"] for x in results),
        results=results,
    )


def aggregate(b):
    summary = campaign(b)
    write(b.root / "summary.json", summary)
    write(
        b.root.parent / "index" / (b.m["experiment_id"] + ".json"),
        {k: v for k, v in summary.items() if k != "results"}
        | {
            "summary": b.m["experiment_id"] + "/summary.json",
            "summary_sha256": digest(b.root / "summary.json"),
        },
    )
    return summary

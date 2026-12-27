"""Turn the measured ledgers into the summary, the tables and the figures."""

import csv

from statistics import median

from study import CANDIDATE, ROUNDS, SERVED, STOCK, STUDIES, VISITS, groups
from tools.aggregate import source_key, summarize
from tools.metrics import require
from tools.plot import AXES, axis, plt, point, render
from tools.validate import HOME, digest, read, validate, write

FIGURE_STUDY = {"sweep": "individual", "mtp": "individual",
                "parallel": "pair", "scaling": "scale"}
# 8 divides by the resident memory, which leaves out most of what LWIE holds on the GPU. 9 plots energy,
# which this study does not measure. 11 compares versions of LWIE.
LEFT_OUT = (8, 9, 11)
METRICS = ("prefill_ns", "prefill_tps", "ttft_ns", "first_interval_ns", "generation_ns", "generation_tps",
           "total_ns", "requests_hour", "speedup", "generation_peak_bytes", "gpu_allocated_bytes",
           "tokens_per_gib", "metal_gib", "accepted_per_verification", "occupied_at_first")
DRAFTS = ("verification_steps", "draft_tokens_proposed", "draft_tokens_accepted",
          "draft_tokens_rejected", "fallback_tokens", "bonus_tokens")
REPEATED = ("total_ns", "prefill_tps", "generation_tps")
DEFAULT = (
    ("prefill", "Prefill", "prefill_tps"),
    ("generation", "Generation", "generation_tps"),
    ("request", "Completed requests per hour", "requests_hour"),
)
ORDER = [STOCK, STOCK + "-mtp", CANDIDATE, CANDIDATE + "-mtp", SERVED]
UNITS = {"metal_gib": ["Metal allocation / 2^30", "Metal allocation (GiB)"]}


# Measured rounds ------------------------------------------------------------

def usable(row):
    return row["status"] in ("completed", "mismatch") and not row["excluded"]


def complete_rounds(members, case_id, indexed):
    """The first run of each round in which every arm finished both visits under the rules."""
    found = {}
    for i in sorted({key[3] for key in indexed if key[1] == case_id}):
        rows = [indexed.get((owner, case_id, arm, i, v)) for owner, arm in members for v in VISITS]
        if all(row is not None and usable(row) for row in rows):
            found.setdefault(i % ROUNDS, i)
    return sorted(found.values())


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
                row = dict(study=study, owner=owner, case_id=case_id, arm=arm, visit=visit,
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


# Joint passes ---------------------------------------------------------------

def timings(visit):
    """The metrics of one visit, with the definitions of the main schedule."""
    rows = visit["requests"]
    start, first = min(r["arrival_ns"] for r in rows), min(r["first_token_ns"] for r in rows)
    generation = max(r["last_token_ns"] for r in rows) - first
    total = max(r["delivery_end_ns"] for r in rows) - start
    prefill = max(r["prefill_end_ns"] for r in rows) - min(r["prefill_start_ns"] for r in rows)
    return dict(total_ns=total, requests_hour=3600e9 * len(rows) / total, ttft_ns=first - start,
                generation_ns=generation, generation_tps=1e9 * sum(r["actual_output"] - 1 for r in rows) / generation,
                prefill_ns=prefill, prefill_tps=1e9 * sum(r["actual_input"] for r in rows) / prefill,
                occupied_at_first=rows[0]["actual_input"])


def described(values):
    return dict(n=len(values), median=median(values), minimum=min(values), maximum=max(values), ci95=None)


def join(rows, joint):
    """Put the joint passes of LWIE in place of the turns of the main schedule. Return the control's values."""
    kept = {}
    for r in joint:
        if r["accepted"]:
            require(all(all(v["same"]) for v in r["visits"].values()), f"Outputs of {r['case_id']} in the joint pass")
            kept.setdefault((r["study"], r["case_id"], r["arm"]), []).append(r)
    found = {(r["study"], r["case_id"], r["arm"], r["visit"]): r for r in rows}
    for row in rows:
        if row["study"] in ("pair", "scale") and row["arm"] == CANDIDATE + "-mtp" and (row["study"], row["case_id"], row["arm"]) not in kept:
            row.update(stats={}, drafts=None, issues=["Still to be measured in one joint pass"])
    control = []
    for (study, case_id, arm), runs in sorted(kept.items()):
        for visit in VISITS:
            values = [timings(r["visits"][visit]) for r in sorted(runs, key=lambda r: r["round"])]
            stats = {m: described([v[m] for v in values]) for m in values[0]}
            row = found[study, case_id, arm, visit]
            if arm == STOCK + "-mtp":
                control.append(dict(case_id=case_id, visit=visit, values=stats["total_ns"],
                                    schedule=row["stats"]["total_ns"]))
                continue
            row.update(stats=stats, drafts=None, joint=True, build=runs[0].get("build"), rounds=[r["round"] for r in runs],
                       runs=[dict(experiment=row["experiment_id"], run=f"joint-{r['round']}-{r['attempt']}", pair="", trial="")
                             for r in runs])
    return control


def renew(rows, later):
    """Put the passes of a later LWIE revision in place of its rows. Return what they replace and the control's values."""
    found = {(r["study"], r["case_id"], r["arm"], r["visit"]): r for r in rows}
    kept = {}
    for r in later:
        if r["accepted"]:
            require(all(all(v["same"]) for v in r["visits"].values()), f"Outputs of {r['case_id']} in the later revision")
            kept.setdefault((r["study"], r["case_id"], r["arm"]), []).append(r)
    replaced, control = [], []
    for (study, case_id, arm), runs in sorted(kept.items()):
        runs.sort(key=lambda r: r["round"])
        for visit in VISITS:
            values = [timings(r["visits"][visit]) for r in runs]
            stats = {m: described([v[m] for v in values]) for m in values[0]}
            row = found[study, case_id, arm, visit]
            if arm.startswith(STOCK):
                control.append(dict(case_id=case_id, arm=arm, visit=visit, **{
                    m: dict(later=stats[m], published=row["stats"][m]) for m in ("total_ns", "generation_tps")}))
                continue
            require(len({(r["version"], r["commit"]) for r in runs}) == 1, "One later revision")
            replaced.append(dict(study=study, case_id=case_id, arm=arm, visit=visit,
                                 stats={m: row["stats"][m] for m in REPEATED}, runs=row["runs"]))
            row.update(stats=stats, rounds=[r["round"] for r in runs], version=runs[0]["version"], commit=runs[0]["commit"],
                       date=runs[0]["at"][:10], build=runs[0].get("build"),
                       runs=[dict(experiment=row["experiment_id"], run=f"again-{r['round']}-{r['attempt']}", pair="", trial="")
                             for r in runs])
    return replaced, control


def refused(joint):
    """The joint processes that broke a rule, with the values that were left out."""
    return [dict(case_id=r["case_id"], arm=r["arm"], round=r["round"], attempt=r["attempt"], visit=visit,
                 reasons=([r["rule"]] if r["rule"] else []) + v["verdict"]["reasons"], values=timings(v))
            for r in joint if not r["accepted"] for visit, v in r["visits"].items()]


def shared_prefix(steps, limit):
    """Draft counts of the verifications that end within the first `limit` output tokens."""
    at, out = 1, dict.fromkeys(DRAFTS, 0)
    for s in steps:
        at += s["accepted"] + s["bonus"] + s["fallback"]
        if at > limit:
            break
        for field, value in zip(DRAFTS, (1, s["proposed"], s["accepted"], s["rejected"], s["fallback"], s["bonus"]), strict=True):
            out[field] += value
    return out


def compare_prefix(rows, records):
    """Where the texts part, compare the drafts over the tokens that both engines share."""
    ledger = {r["run_id"]: r for rs in records.values() for r in rs}
    for row in rows:
        if not row["diagnostic"] or not row["arm"].endswith("-mtp"):
            continue
        limit = min(d["first_mismatch"]["index"] for d in row["diagnostic"])
        for other in rows:
            if (other["case_id"], other["study"], other["visit"]) != (row["case_id"], row["study"], row["visit"]):
                continue
            runs = [ledger[k["run"]] for k in other["runs"]]
            counts = [shared_prefix(q["mtp"]["steps"], limit) for r in runs for q in r["requests"]]
            ratios = [c["draft_tokens_accepted"] / c["verification_steps"] for c in counts]
            other["shared_tokens"] = limit
            other["drafts"] = {f: sum(c[f] for c in counts) for f in DRAFTS}
            estimate = other["drafts"]["draft_tokens_accepted"] / other["drafts"]["verification_steps"]
            other["stats"] = dict(other["stats"], accepted_per_verification=dict(described(ratios), estimate=estimate),
                                  occupied_at_first=described([runs[0]["requests"][0]["actual_input"]]))


# Summary --------------------------------------------------------------------

def middle(row, metric):
    stat = (row or {}).get("stats", {}).get(metric)
    return stat and stat.get("estimate", stat["median"])


def finish(rows):
    """Add the metrics that rest on the stock request time or on Metal memory."""
    found = {(r["study"], r["case_id"], r["arm"], r["visit"]): r for r in rows}
    for r in rows:
        stats = r["stats"]
        memory = stats.get("gpu_allocated_bytes")
        if memory and memory["median"]:
            stats["metal_gib"] = {k: v / 2**30 if k in ("median", "minimum", "maximum") else v
                                  for k, v in memory.items()}
        stock = middle(found.get((r["study"], r["case_id"], STOCK, r["visit"])), "total_ns")
        if stock and "total_ns" in stats:
            t = stats["total_ns"]
            stats["speedup"] = dict(n=t["n"], median=stock / t["median"], minimum=stock / t["maximum"],
                                    maximum=stock / t["minimum"], ci95=None)


def repeatability(rows):
    """How far the two rounds of each point lie apart, as a fraction of the smaller one."""
    out = []
    for r in rows:
        for metric in REPEATED:
            stat = r["stats"].get(metric)
            if stat and stat["n"] > 1:
                out.append(dict(study=r["study"], case_id=r["case_id"], arm=r["arm"], visit=r["visit"], metric=metric,
                                spread=stat["maximum"] / stat["minimum"] - 1))
    return out


def judged(bundle, row):
    return bundle.root.parents[1] / "conditions" / bundle.m["experiment_id"] / row["trial_id"] / "judged.json"


def machine(bundles, records, joint):
    """How the Mac ran during the accepted processes, as the lowest and highest value of each engine."""
    found = {}
    for key, b in bundles.items():
        for row in records[key]:
            if usable(row):
                state = read(judged(b, row))
                engine = found.setdefault(("llama.cpp" if row["engine"].startswith(STOCK) else "LWIE", row["visit"]), [])
                engine.append(dict(state["visits"][row["visit"]], start_c=state["start"]["gpu_c"]))
    for r in joint:
        if r["accepted"]:
            for visit, v in r["visits"].items():
                name = ("llama.cpp, " if r["arm"].startswith(STOCK) else "LWIE, ") + r.get("series", "joint")
                found.setdefault((name, visit), []).append(dict(v["verdict"], start_c=r["start_c"]))
    return [dict(engine=engine, visit=visit, requests=len(rows), **{
        name: [min(r[name] for r in rows if name in r), max(r[name] for r in rows if name in r)]
        for name in ("start_c", "mhz", "clock_share", "gpu_c_max", "rpm_min")})
        for (engine, visit), rows in sorted(found.items())]


def left_out(bundles, records):
    """The requests that a rule excluded, with their reason and the values they gave."""
    found = []
    for key, b in bundles.items():
        for row in records[key]:
            if not row["excluded"]:
                continue
            state = read(judged(b, row))
            stats = {}
            if row["status"] == "completed":
                stats, _ = summarize([row], [], [], b.p["noise_budget_ns"])
            found.append(dict(study=key, case_id=row["case_id"], arm=row["engine"], iteration=row["iteration"], visit=row["visit"],
                              rule=row["exclusion_reason"], reason=state["reason"],
                              values={m: stats[m]["median"] for m in REPEATED if m in stats}))
    return found


def summarize_all(bundles, joint=(), later=()):
    records = {k: validate(b) for k, b in bundles.items()}
    rows = measured(bundles, records)
    compare_prefix(rows, records)
    control = join(rows, joint)
    replaced, again = renew(rows, later)
    joint = [*joint, *later]
    finish(rows)
    engines = dict(bundles["individual"].m["engines"], **bundles["served"].m["engines"])
    return dict(
        schema_version=1, rounds=ROUNDS, synthetic=any(b.m["synthetic"] for b in bundles.values()),
        dates=sorted({r["started_at"][:10] for rs in records.values() for r in rs}),
        repeatability=repeatability(rows), machine=machine(bundles, records, joint),
        excluded=left_out(bundles, records), control=control, joint_refused=refused(joint),
        studies={k: dict(experiment_id=b.m["experiment_id"], manifest_sha256=b.sha,
                         ledger_sha256=digest(b.root / "runs.jsonl"), visits=len(records[k]),
                         excluded=sum(r["excluded"] for r in records[k]),
                         statuses={s: sum(r["status"] == s for r in records[k])
                                   for s in sorted({r["status"] for r in records[k]})})
                 for k, b in bundles.items()},
        versions={arm: engines[arm]["version"] for arm in (STOCK, CANDIDATE)},
        revisions={arm: engines[arm]["commit"] for arm in (STOCK, CANDIDATE)},
        replaced=replaced, later_control=again, results=rows)


class Index:
    """Values by study, case, arm and visit."""

    def __init__(self, summary):
        self.summary = summary
        self.rows = {(r["study"], r["case_id"], r["arm"], r["visit"]): r for r in summary["results"]}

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
    return f"LWIE {summary['versions'][CANDIDATE]}" + (" · default load" if base == SERVED else " · MTP" if arm != base else "")


def named(summary, row):
    """The label of an arm, with the LWIE version that measured this row."""
    text = label(summary, row["arm"])
    return text.replace(summary["versions"][CANDIDATE], row["version"]) if row.get("version") else text


def drafting(row):
    """How an arm with MTP chose its drafts. The ordinary load names its own policy."""
    if not row["arm"].endswith("-mtp"):
        return ""
    return ", adaptive drafts" if row.get("joint") else ", 4 drafts"


# Figures --------------------------------------------------------------------

def panels(definition):
    """Every panel of the first study in its order and split, then the ordinary load."""
    out = []
    for spec in definition["figures"]:
        if spec["number"] in LEFT_OUT:
            continue
        if spec["subset"] == "scaling":
            # Generation alone hides the prompts, which are most of the time that a caller waits.
            spec = dict(spec, metrics=["generation_tps", "requests_hour"])
        if spec["subset"] == "mtp":
            out.append(dict(spec, mode=None, arms=(STOCK + "-mtp", CANDIDATE + "-mtp")))
            continue
        for name, suffix in (("off", ""), ("on", "-mtp")):
            out.append(dict(spec, title=f"{spec['title']} · MTP {name}", output=f"{spec['output']}-mtp-{name}",
                            mode=name, arms=(STOCK + suffix, CANDIDATE + suffix)))
    for key, title, metric in DEFAULT:
        out.append(dict(number=None, title=f"{title}, ordinary LWIE load", subset="sweep", metrics=[metric],
                        axis="Input tokens (K)", output=f"default-{key}", mode=None, arms=(STOCK, STOCK + "-mtp", SERVED)))
    return out


def panel_records(bundles, index, spec, visit):
    study = FIGURE_STUDY[spec["subset"]]
    records, gaps = [], []
    for (owner, case_id, arm, seen), r in index.rows.items():
        if owner != study or seen != visit or arm not in spec["arms"]:
            continue
        b = bundles[r["owner"]]
        case = b.cases[case_id]
        if spec["subset"] not in case["subsets"] or (spec["subset"] != "mtp" and case["content_class"] != "code"):
            continue
        x = axis(case, spec["subset"])
        for metric in spec["metrics"]:
            stat = r["stats"].get(metric)
            if r["issues"] and stat is None:
                gaps.append(dict(case=case_id, arm=arm, x=x, metric=metric, reason=" | ".join(r["issues"])))
            if stat is None:
                continue
            borrowed = "generation_tps" if metric in UNITS else metric
            q = point(b, dict(r, engine=arm, controls=[], stats=dict(r["stats"], **{borrowed: stat})), x, borrowed)
            q.update(metric=metric, arm=arm, label=named(index.summary, r) + drafting(r) + (f", {r['date']}" if r.get("date") else ""), experiment=r["experiment_id"],
                     manifest_sha256=r["manifest_sha256"], low=None, high=None,
                     color="#006a96" if arm.removesuffix("-mtp") == STOCK else "#b74b09",
                     unit=UNITS[metric][1] if metric in UNITS else q["unit"])
            # The manifest names the build of the main schedule. Later passes have their own.
            q.update(r.get("build") or {})
            if stat["n"] > 1 and metric != "accepted_per_verification":
                q.update(low=stat["minimum"], high=stat["maximum"])
            records.append(q)
    return records, gaps


def sample_note(summary, records):
    """The rounds behind the points, and the points that rest on fewer."""
    most = max(r["n"] for r in records)
    fewer = sorted({(r["label"].split(" ")[0], r["x"], r["n"]) for r in records if r["n"] < most})
    seen = {r["revision"] for r in records}
    dates = sorted({*summary["dates"], *(r["date"] for r in summary["results"] if r.get("commit") in seen)})
    note = f"n = {most}, " + " to ".join(dict.fromkeys(dates[:1] + dates[-1:]))
    if fewer:
        names = {name for name, _, _ in fewer}
        whole = all(r["n"] < most for r in records if r["label"].split(" ")[0] in names)
        note += " · n = 1: " + ", ".join(sorted(names) if whole else [f"{name} at {x}" for name, x, _ in fewer])
    return note


def figures(bundles, summary, out):
    definition = read(HOME / "schemas/figures-v1.json")
    index = Index(summary)
    units = dict(definition["definitions"], **UNITS)
    for visit in VISITS:
        for spec in panels(definition):
            records, gaps = panel_records(bundles, index, spec, visit)
            require(records, f"Points for {spec['output']}")
            note = sample_note(summary, records)
            seen = {r["x"] for r in records}
            labels = [x for x in AXES[spec["subset"]] if spec["subset"] != "mtp" or x in seen]
            if spec["subset"] == "mtp":
                shared = {r["case_id"]: r["shared_tokens"] for r in summary["results"] if r.get("shared_tokens")}
                for r in records:
                    if r["case_id"] in shared:
                        r["x"] = f"{r['x']}\n(first {shared[r['case_id']]} tokens)"
                labels = list(dict.fromkeys(r["x"] for x in labels for r in records if r["x"].split("\n")[0] == x))
            render(dict(spec, axis=f"{spec['axis']}\n{note}"), units, ORDER, out / visit, records, gaps, labels,
                   summary["synthetic"], "standard")
            if spec["subset"] == "mtp" and not summary["synthetic"]:
                acceptance_bars(spec, records, labels, f"{note}, {visit} visit", out / visit)
            write(out / visit / (spec["output"] + ".missing.json"),
                  dict(status="incomplete" if gaps else "observed", gaps=gaps, synthetic=summary["synthetic"],
                       samples=note, whiskers="Smallest and largest observation"))


def cells(summary, path):
    """Every arm and visit in one flat table."""
    parts = ("median", "minimum", "maximum")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["study", "case_id", "arm", "visit", "samples",
                         *(f"{m}_{s}" for m in METRICS for s in parts), "issues", "experiment", "runs", "version", "revision"])
        for r in summary["results"]:
            base = STOCK if r["arm"].startswith(STOCK) else CANDIDATE
            stats = [r["stats"].get(m, {}).get(s) for m in METRICS for s in parts]
            writer.writerow([r["study"], r["case_id"], r["arm"], r["visit"], len(r["runs"]),
                             *("" if v is None else v for v in stats), " | ".join(r["issues"]),
                             r["experiment_id"], " ".join(x["run"] for x in r["runs"]),
                             r.get("version") or summary["versions"][base], r.get("commit") or summary["revisions"][base]])


def acceptance_bars(spec, records, labels, note, out):
    """The kinds of text have no order, so bars take the place of the shared line chart."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.11, right=0.965, top=0.8, bottom=0.22)
    one = records[0]
    fig.text(0.055, 0.923, spec["title"], weight="bold", fontsize=17, color="#182738")
    fig.text(0.055, 0.86, f"{one['model']} · {one['quantization']}  /  {one['device']}  /  one request of 10K  /  4 drafts per verification in both engines",
             fontsize=10, color="#344d63")
    for i, arm in enumerate(spec["arms"]):
        members = {r["x"]: r for r in records if r["arm"] == arm}
        bars = ax.bar([x + (i - 0.5) * 0.36 for x in range(len(labels))], [members[x]["value"] for x in labels], width=0.34,
                      color=members[labels[0]]["color"], label=members[labels[0]]["label"])
        ax.bar_label(bars, [f"{members[x]['value']:.2f}" for x in labels], padding=3, fontsize=10)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(note, labelpad=9)
    ax.set_ylabel(one["unit"])
    ax.grid(axis="y", color="#dce4ec", lw=0.8)
    ax.set_axisbelow(True)
    ax.margins(y=0.12)
    fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.015))
    for ext in ("svg", "png"):
        fig.savefig(out / f"{spec['output']}.{ext}", dpi=155, facecolor="white", metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def held(memory):
    """The memory of each arm and size over the rounds, checked against the reference outputs."""
    require(all(v["same"] for r in memory for v in r["visits"].values()), "Outputs of the memory processes")
    groups = {}
    for r in sorted(memory, key=lambda r: r.get("round", 1)):
        groups.setdefault((r["input_tokens"], r["arm"]), []).append(r)
    return [dict(arm=arm, input_tokens=size, visits={
                visit: {k: described([r["visits"][visit][k] for r in rows]) for k in ("lowest", "peak")} for visit in VISITS})
            for (size, arm), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], ORDER.index(kv[0][1])))]


def memory_figure(summary, out):
    """Wired memory of both engines, one bar for each arm and prompt size."""
    rows = summary["memory"]
    sizes = sorted({r["input_tokens"] for r in rows})
    fig, axs = plt.subplots(1, len(sizes), figsize=(12, 5.0), squeeze=False, sharex=True)
    fig.subplots_adjust(left=0.2, right=0.965, top=0.78, bottom=0.14, wspace=0.08)
    fig.text(0.035, 0.92, "Memory while generating", weight="bold", fontsize=17, color="#182738")
    fig.text(0.035, 0.85, f"OmniCoder-9B · Q8_0  /  M5 Pro  /  one request, first visit  /  solid: held throughout, light: peak  /  n = {rows[0]['visits']['first']['peak']['n']}", fontsize=10, color="#344d63")
    for size, ax in zip(sizes, axs[0]):
        members = [r for r in rows if r["input_tokens"] == size]
        low, high = ([r["visits"]["first"][k]["median"] / 2**30 for r in members] for k in ("lowest", "peak"))
        colors = ["#006a96" if r["arm"].removesuffix("-mtp") == STOCK else "#b74b09" for r in members]
        bars = ax.barh(range(len(members)), high, height=0.6, color=colors, alpha=0.45)
        ax.barh(range(len(members)), low, height=0.6, color=colors)
        ax.bar_label(bars, [f"{a:.2f} to {b:.2f}" for a, b in zip(low, high)], padding=4, fontsize=10)
        ax.set_yticks(range(len(members)), [label(summary, r["arm"]) for r in members] if ax is axs[0][0] else [""] * len(members))
        ax.invert_yaxis()
        ax.set_title(f"{size // 1000}K prompt", fontsize=11, loc="left")
        ax.set_xlabel("Wired memory above the idle Mac (GiB)")
        ax.grid(axis="x", color="#dce4ec", lw=0.8)
        ax.set_axisbelow(True)
        ax.margins(x=0.3)
    for ext in ("svg", "png"):
        fig.savefig(out / f"memory.{ext}", dpi=155, facecolor="white", metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def generate(bundles, out, joint=(), memory=(), later=()):
    out.mkdir(parents=True)
    summary = summarize_all(bundles, joint, later)
    summary["memory"] = held(memory)
    write(out / "summary.json", summary)
    cells(summary, out / "cells.csv")
    figures(bundles, summary, out / "figures")
    if memory:
        memory_figure(summary, out / "figures")
    return summary

"""Build every chart and its source table from the same validated points."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.artifacts import checksum, write
from tools.matrix import CONTENT, SWEEP
from tools.metrics import require

plt.rcParams.update(
    {
        "svg.hashsalt": "lwie-v1",
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

AXES = {
    "sweep": [f"{x // 1000}K" for x in SWEEP],
    "parallel": ["1", "2"],
    "scaling": ["1", "2", "4", "8"],
    "mtp": list(CONTENT),
}
FIELDS = (
    "metric",
    "unit",
    "x",
    "label",
    "arm",
    "value",
    "low",
    "high",
    "n",
    "experiment",
    "manifest_sha256",
    "case_id",
    "visit",
    "scope",
    "revision",
    "revision_utc",
    "build_sha256",
    "run_ids",
    "reference_runs",
    "model",
    "quantization",
    "device",
    "capacity",
    "input_tokens",
    "output_tokens",
    "concurrency",
    "decoding",
    "occupied_at_first",
    "mtp",
    "color",
)


def axis(c, subset):
    n = c["input_tokens"]
    x = c["concurrency"]
    if subset == "sweep" and x == 1 and n in SWEEP:
        return f"{n // 1000}K"
    if subset == "mtp" and x == 1 and n == 10000:
        return c["content_class"]
    if subset == "parallel" and x in [1, 2] and n == 50000:
        return str(x)
    if subset == "scaling" and n == 10000 and x in [1, 2, 4, 8]:
        return str(x)
    if subset == "history" and x == 1:
        return "history"


def group_key(b, c, r, spec):
    key = [r["cohort"]]
    if spec["subset"] == "history":
        key.extend(
            [
                c["workload_id"],
                c["dataset_id"],
                c["input_tokens"],
                c["content_class"],
                [l["tokens"]["sha256"] for l in c["lanes"]],
                [l["reference"]["sha256"] for l in c["lanes"]],
                b.m["engines"][r["engine"]]["options"],
            ]
        )
    return r["visit"] + "-" + checksum(key)[:12]


def point(b, r, x, metric):
    m = b.m
    k = r["engine"]
    e = m["engines"][k]
    c = b.cases[r["case_id"]]
    stat = r["stats"][metric]
    lo, hi = stat["ci95"] or (None, None)
    return dict(
        metric=metric,
        unit=b.figures["definitions"][metric][1],
        x=x,
        label=e["name"] + (" · MTP" if e["mtp"] else ""),
        arm=k,
        value=stat.get("estimate", stat["median"]),
        low=lo,
        high=hi,
        n=stat["n"],
        experiment=m["experiment_id"],
        manifest_sha256=b.sha,
        visit=r["visit"],
        scope=m["scope"],
        revision=e["commit"],
        revision_utc=e["revision_utc"],
        build_sha256=e["binary"]["sha256"],
        color=e["color"],
        mtp=e["mtp"],
        run_ids=" ".join(q["run"] for q in r["runs"]),
        reference_runs=" ".join(q["run"] for q in r["controls"]),
        model=m["model"]["name"],
        quantization=m["model"]["quantization"],
        device=m["hardware"]["device"],
        capacity=c["context_capacity"],
        occupied_at_first=r["stats"]["occupied_at_first"]["median"],
        **{
            k: c[k]
            for k in (
                "case_id",
                "input_tokens",
                "output_tokens",
                "concurrency",
                "decoding",
            )
        },
    )


def points(group, spec, view):
    subset = spec["subset"]
    labels = AXES.get(subset, [])
    records = []
    gaps = []
    known = set()
    builds = {}
    methods = defaultdict(set)
    for b, r in group:
        c = b.cases[r["case_id"]]
        e = b.m["engines"][r["engine"]]
        if subset not in c["subsets"] or (subset == "mtp" and not e["mtp"]):
            continue
        if subset != "mtp" and c["content_class"] != "code":
            continue
        x = axis(c, subset)
        if not x:
            continue
        if subset == "history":
            if (
                c["case_id"] != b.p["history_case"]
                or e["mtp"]
                or e["name"] != b.m["engines"][b.m["candidate"]]["name"]
            ):
                continue
            x = e["commit"][:8] + " · " + e["binary"]["sha256"][:6]
            builds[x] = (e["revision_utc"], e["commit"], e["binary"]["sha256"])
        known.add(x)
        reason = None
        for key, val in b.figures["filters"].items():
            if c.get(key, b.m["configuration"].get(key)) != val:
                reason = "Case differs from standard " + key
        if (
            subset == "sweep"
            and r["engine"] not in b.figures["series_order"]
            and "history" in c["subsets"]
            and e["name"] == b.m["engines"][b.m["candidate"]]["name"]
        ):
            continue
        for metric in spec["metrics"]:
            issue = reason or r["gaps"].get(metric)
            if issue:
                gaps.append(
                    dict(
                        case=c["case_id"],
                        arm=r["engine"],
                        x=x,
                        metric=metric,
                        reason=issue,
                        details=r["issues"],
                    )
                )
                continue
            data = point(b, r, x, metric)
            if metric in ("tokens_per_joule", "tokens_per_gib"):
                method = "energy" if metric == "tokens_per_joule" else "rss"
                methods[metric].add(checksum(r["methods"][method]))
            records.append(data)
    if subset == "history":
        labels = sorted(builds, key=builds.get)
        records.sort(
            key=lambda q: (q["revision_utc"], q["revision"], q["build_sha256"])
        )
        if len({q["revision"] for q in records}) < 2:
            gaps.append(
                dict(reason="History requires two measured compatible revisions")
            )
            records = []
    for missing in sorted(set(labels) - known):
        gaps.append(dict(x=missing, reason="Case absent from selected subset"))
    for metric, keys in methods.items():
        if len(keys) > 1:
            gaps.append(dict(metric=metric, reason="Incompatible measurement methods"))
            records = [q for q in records if q["metric"] != metric]
    if subset not in ("history", "mtp"):
        # A reference in isolation conveys no measured comparison.
        covered = {
            (r["metric"], r["x"])
            for r in records
            if r["arm"] != b.figures["reference_arm"]
        }
        paired = []
        for r in records:
            if (r["metric"], r["x"]) in covered:
                paired.append(r)
            else:
                gaps.append(
                    dict(
                        x=r["x"],
                        metric=r["metric"],
                        reason="Only the control qualifies",
                    )
                )
        records = paired
    if view == "occupied" and subset == "sweep":
        for q in records:
            q["x"] = str(q["occupied_at_first"])
        labels = sorted({q["x"] for q in records}, key=float)
    return records, gaps, labels


def render(spec, definitions, order, folder, records, gaps, labels, synthetic, view):
    folder.mkdir(parents=True, exist_ok=True)
    name = spec["output"]
    status = "blocked" if not records else "incomplete" if gaps else "qualified"
    if not records and not gaps:
        gaps = [dict(reason="Matching observations required")]
    write(
        folder / (name + ".missing.json"),
        dict(status=status, gaps=gaps, synthetic=synthetic),
    )
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    for extension in ("svg", "png"):
        (folder / (name + "." + extension)).unlink(missing_ok=True)
    if not records:
        return
    panels = spec["metrics"]
    fig, axs = plt.subplots(
        1, len(panels), figsize=(10 if len(panels) == 1 else 12, 5.6), squeeze=False
    )
    fig.subplots_adjust(left=0.11, right=0.965, top=0.75, bottom=0.22, wspace=0.3)
    history = spec["subset"] == "history"
    title = spec["title"] + ("   /   SYNTHETIC" if synthetic else "")
    fig.text(0.055, 0.923, title, weight="bold", fontsize=17, color="#182738")
    one = records[0]

    def distinct(field):
        return ", ".join(str(x) for x in sorted({p[field] for p in records}))

    if spec["subset"] == "sweep":
        inputs = "10K–110K"
    else:
        inputs = ", ".join(f"{x:,}" for x in sorted({p["input_tokens"] for p in records}))
    fig.text(
        0.055,
        0.86,
        f"{one['model']} · {one['quantization']}  /  {one['device']}  /  {one['scope']}, {one['visit']} visit  /  {one['decoding']}",
        fontsize=10,
        color="#344d63",
    )
    fig.text(
        0.055,
        0.81,
        f"{one['capacity']:,} capacity per sequence   ·   {inputs} input   ·   {one['output_tokens']:,} output   ·   {distinct('concurrency')} concurrent",
        fontsize=10,
        color="#344d63",
    )
    legend = {}
    for metric, ax in zip(panels, axs[0]):
        series = defaultdict(list)
        for q in records:
            if q["metric"] == metric:
                series[q["label"] if history else q["arm"], q["label"]].append(q)

        def position(k):
            return order.index(k[0]) if k[0] in order else len(order)

        drawn = set()
        for k in sorted(series, key=position):
            entries = series[k]
            # Another label of the same arm is another build: it has its own marker and no line to the first.
            again = k[0] in drawn
            drawn.add(k[0])
            by_x = {q["x"]: q for q in entries}
            require(
                len(by_x) == len(entries),
                "Repeated series point requires a separate cohort",
            )
            q = entries[0]
            vals = [by_x.get(x, {}).get("value", float("nan")) for x in labels]
            line = ax.plot(
                range(len(labels)),
                vals,
                ("D" if again else "s" if q["mtp"] else "o")
                + ("" if again and len(entries) == 1 else "--" if q["mtp"] else "-"),
                linewidth=2,
                markersize=8 if again else 6,
                color=q["color"],
                markerfacecolor="white" if q["mtp"] else q["color"],
                label=q["label"],
            )[0]
            legend[q["label"]] = line
            for i, x in enumerate(labels):
                p = by_x.get(x)
                if p and p["low"] is not None:
                    ax.vlines(i, p["low"], p["high"], colors=q["color"], lw=2, zorder=3)
        if metric == "speedup":
            ax.axhline(1, color="#61717e", lw=1, linestyle=":")
        ax.set_xticks(range(len(labels)), labels, rotation=25 if len(labels) > 7 else 0)
        ax.set_xlabel(
            "Occupied at first output (tokens)"
            if view == "occupied" and spec["subset"] == "sweep"
            else spec["axis"],
            labelpad=9,
        )
        ax.set_ylabel(definitions[metric][1])
        ax.grid(axis="y", color="#dce4ec", lw=0.8)
        ax.set_axisbelow(True)
        ax.margins(y=0.15)
        ax.set_xlim(-0.45, len(labels) - 0.55)
        ax.tick_params(labelsize=9)
    fig.legend(
        legend.values(),
        legend,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    for ext in ("svg", "png"):
        fig.savefig(
            folder / f"{name}.{ext}",
            dpi=155,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else {},
        )
    plt.close(fig)


def plot(bundles, root, synthetic=False, view="standard"):
    require(
        bundles
        and all(
            b.m["synthetic"] == synthetic and b.sha == s["manifest_sha256"]
            for b, s in bundles
        ),
        "Use matched bundles and explicitly select synthetic data",
    )
    spec = bundles[0][0].figures
    groups = defaultdict(list)
    for b, summary in bundles:
        for r in summary["results"]:
            groups[r["cohort"]].append((b, r))
    for original in spec["figures"]:
        item = original
        if view == "through-first":
            if item["number"] != 4:
                continue
            item = dict(
                item,
                title="Input through first output",
                metrics=["through_first_tps"],
                output="through-first",
            )
        elif view == "occupied" and item["subset"] != "sweep":
            continue
        for cohort, rows in groups.items():
            buckets = defaultdict(list)
            for b, r in rows:
                c = b.cases[r["case_id"]]
                if item["subset"] == "history" and "history" not in c["subsets"]:
                    continue
                k = group_key(b, c, r, item)
                if len(bundles) == 1:
                    k = r["visit"] + "-" + cohort[:12]
                elif item["subset"] != "history":
                    k += "-" + b.m["experiment_id"]
                buckets[k].append((b, r))
            if not buckets and item["subset"] == "history":
                buckets[rows[0][1]["visit"] + "-" + cohort[:12]] = []
            for key, part in buckets.items():
                data, gaps, labels = points(part, item, view)
                render(
                    item,
                    spec["definitions"],
                    spec["series_order"],
                    Path(root) / key,
                    data,
                    gaps,
                    labels,
                    synthetic,
                    view,
                )
    write(
        Path(root) / "cohorts.json",
        dict(
            protocol_change=len(groups)
            > len({r["visit"] for b, s in bundles for r in s["results"]}),
            groups={
                k: sorted({b.m["experiment_id"] for b, r in rows})
                for k, rows in groups.items()
            },
        ),
    )

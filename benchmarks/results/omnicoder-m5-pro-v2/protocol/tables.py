"""Build a visit-by-visit index and complete cell statistics, including gaps."""

import csv

from tools.metrics import require
from tools.validate import read

METRICS = (
    "load_ns",
    "reset_ns",
    "prefill_ns",
    "prefill_tps",
    "ttft_ns",
    "first_interval_ns",
    "generation_ns",
    "generation_tps",
    "total_ns",
    "requests_hour",
    "speedup",
    "generation_peak_bytes",
    "tokens_per_gib",
    "accepted_per_verification",
    "acceptance_fraction",
)


def fields(name, stat):
    interval = stat.get("ci95") or [None, None]
    return {
        f"{name}_{key}": value
        for key, value in zip(
            ("median", "minimum", "maximum", "low", "high"),
            [stat.get("median"), stat.get("minimum"), stat.get("maximum"), *interval],
            strict=True,
        )
    }


def figure_links(visit, name, status):
    base = f"figures/{visit}/{name}"
    values = [f"[{status}]({base}.missing.json)", f"[CSV]({base}.csv)"]
    if status != "blocked":
        values.extend([f"[SVG]({base}.svg)", f"[PNG]({base}.png)"])
    return " · ".join(values)


def cell(result):
    info = dict(
        case_id=result["case_id"],
        arm=result["engine"],
        visit=result["visit"],
        samples=len(result["runs"]),
        experiment=result.get("experiment_id"),
        reference=result["reference"],
        decision=result["decision"],
    )
    for key in METRICS:
        stat = result["stats"].get(key, {})
        info.update(fields(key, stat))
        if key in ("accepted_per_verification", "acceptance_fraction"):
            info[key + "_pooled"] = stat.get("estimate")
    for key in (
        "total_ns",
        "prefill_ns",
        "ttft_ns",
        "first_interval_ns",
        "generation_ns",
    ):
        pair = result["comparisons"].get(key, {})
        info.update(fields(key + "_saving", pair.get("paired", {})))
        info[key + "_decision"] = pair.get("decision")
        info[key + "_noise"] = pair.get("noise")
    info["gaps"] = " | ".join(
        f"{key} = {value}" for key, value in sorted(result["gaps"].items()) if key != "tokens_per_joule"
    )
    info["diagnostic_runs"] = " ".join(x["run"] for x in result.get("diagnostic_runs", []))
    info["runs"] = " ".join(x["run"] for x in result["runs"])
    info["controls"] = " ".join(x["run"] for x in result["controls"])
    return info


def tables(bundle, summary, folder):
    rows = [cell(x) for x in summary["results"]]
    require(len(rows) == 130, "65 planned cells per visit")
    with (folder / "cells.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Individual requests by figure and visit",
        "",
        "[Report](../../report.md) · [All cells](cells.csv) · [Validated summary](summary.json) · [Offline reproduction](../../reproduce.md)",
        "",
        "This index covers the original 131,072-position study. The [matched parallel experiments](../../parallel-data/results/coverage.json) supply figures 2, 5 and 7 with their own single-request controls. The cell table retains the original capacity checks for all 65 configurations.",
        "",
        "Each status links to the coverage file for that figure and visit. The CSV lists the values, confidence limits, controls and run IDs of the plotted observations. A blocked figure has a header-only CSV. Read the corresponding coverage file for the reason.",
        "",
        "| Figure | First use | After native reset |",
        "| --- | --- | --- |",
    ]
    for spec in bundle.figures["figures"]:
        name = spec["output"]
        links = []
        for visit in ("first", "reset"):
            path = folder / "figures" / visit
            report = read(path / (name + ".missing.json"))
            status = report["status"]
            require(
                status in ("blocked", "incomplete", "qualified", "observed")
                and not report["synthetic"],
                "Measured coverage",
            )
            for ext in (".png", ".svg"):
                require(
                    (path / (name + ext)).is_file() == (status != "blocked"),
                    "Image availability",
                )
            with (path / (name + ".csv")).open() as f:
                require(
                    bool(list(csv.DictReader(f))) == (status != "blocked"),
                    "Source table availability",
                )
            links.append(figure_links(visit, name, status))
        lines.append(
            f"| {spec['number']} · {spec['title']} | {links[0]} | {links[1]} |"
        )
    lines.extend(
        [
            "",
            "## Read the cell table",
            "",
            "Each row identifies one workload, variant and visit. The summary includes the arm median, minimum, maximum and paired bootstrap limits. Time is in nanoseconds. A positive saving means the control took longer. Confidence limits use the resampled rounds. The draft columns show the per-run median and the pooled estimate separately. Limits for the pooled ratios use pooled resamples.",
            "",
            "Each chart shows descriptive observations. The per-chart CSV identifies the sample count and original manifest for each point. Blank metric fields indicate unavailable observations. The gaps column explains each missing comparison. The raw controls and observations are identified by their run IDs.",
            "",
        ]
    )
    (folder / "index.md").write_text("\n".join(lines))

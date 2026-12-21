"""Verify the frozen pilot offline and render its unscored 10K observations."""

import csv
import sys
from pathlib import Path

from campaign import CURRENT, DEFAULT, ID, SHORT, STOCK_REV
from tools.aggregate import matched
from tools.matrix import ARMS
from tools.metrics import NS, derive, require
from tools.validate import HOME, Bundle, read, validate

PILOT = ID + "-pilot"
STATUS = "Preliminary · one process per arm · unscored"
VISITS = ("first", "reset")


def load_pilot(work):
    marker = work / "pilot-complete.json"
    require(marker.is_file(), "Complete the pilot before creating a preview")
    complete = read(marker)
    bundle = Bundle(work / "experiments" / PILOT)
    rows = validate(bundle)
    require(complete["manifest"] == bundle.sha, "Pilot manifest digest")
    require(complete["run_ids"] == [r["run_id"] for r in rows], "Pilot visit IDs")
    verify(bundle, rows)
    return bundle, rows


def verify(bundle, rows):
    """Check the twelve visits as one diagnostic, including the 100K controls."""
    require(len(rows) == 12, "Six processes with two visits each")
    m = bundle.m
    require(
        m["experiment_id"] == PILOT and not m["synthetic"] and m["scope"] == "loaded",
        "Measured pilot with resident weights",
    )
    files = read(HOME / "results/omnicoder-mtp-identity.json")["files"]
    require(
        m["hardware"]["gpu"].startswith("Apple M5 Pro,")
        and m["model"]["gguf"]["sha256"] == files["omnicoder-9b-q8_0.gguf"]["sha256"],
        "Apple M5 Pro and OmniCoder-9B Q8_0",
    )
    for row in rows:
        require(
            row["status"] == "completed" and not row["excluded"],
            f"Eligible visit {row['run_id']}",
        )
        req = row["requests"][0]
        require(
            req["actual_output"] == 1024
            and req["context_capacity"] == 131_072
            and row["actual_concurrency"] == 1
            and row["observed"]["decoding"] == "greedy",
            "Single greedy sequence at the fixed capacity and budget",
        )

    controls, smoke = rows[:4], rows[4:]
    require(
        [r["observed"]["selection"] for r in controls]
        == ["automatic", "automatic", "explicit", "explicit"],
        "Both visits with automatic and explicit dispatch",
    )
    for row in controls:
        require(
            row["case_id"] == DEFAULT
            and row["phase"] == "default-check"
            and row["engine"] == "lwie"
            and row["requests"][0]["actual_input"] == 100_000,
            "100K LWIE dispatch check",
        )
        for field in ("settings", "dispatch", "module"):
            require(
                row["observed"][field] == controls[0]["observed"][field],
                "Matching 100K " + field,
            )
    for visit in VISITS:
        matched([r for r in smoke if r["visit"] == visit], ARMS, 1)
    for row in smoke:
        require(
            row["case_id"] == SHORT
            and row["phase"] == "warmup"
            and row["requests"][0]["actual_input"] == 10_000,
            "10K diagnostic round",
        )

    for first, reset in zip(rows[::2], rows[1::2]):
        require(
            (first["visit"], reset["visit"]) == VISITS
            and first["trial_id"] == reset["trial_id"],
            "Paired visits",
        )
        require("process.json" in reset["evidence"], "Pinned process link")
        process = read(bundle.directory(reset) / "process.json")
        require(
            process == {"first_run_id": first["run_id"], "exit_code": 0}
            and first["batch_end_ns"] <= reset["batch_start_ns"],
            "Successful shared process",
        )
        require(
            first["load_ns"] is not None
            and first["load_ns"] > 0
            and first["reset_ns"] == 0
            and reset["load_ns"] is None
            and reset["reset_ns"] >= 0,
            "One load followed by native reset",
        )
        source = bundle.directory(first)
        job = read(source / "job.json")
        require(
            job["explicit"] == (first["observed"]["selection"] == "explicit"),
            "Recorded dispatch selection",
        )
        stock = first["engine"].startswith("llama")
        require(
            first["revision"] == (STOCK_REV if stock else CURRENT),
            "Pinned engine revision",
        )
        enabled = first["engine"].endswith("-mtp")
        require(
            job["mtp"] == enabled and first["draft_depth"] == (4 if enabled else 0),
            "Four drafts for enabled arms",
        )
        if enabled:
            filename = "omnicoder-mtp.gguf" if stock else "nextn-only.gguf"
            head = first["draft_model"]
            require(
                head == job["draft_model"]
                and head in read(source / "pins.json")["verified"]
                and head["sha256"] == files[filename]["sha256"],
                "Pinned MTP weights",
            )
            for row in (first, reset):
                counts = row["requests"][0]["mtp"]
                require(
                    counts["draft_tokens_accepted"]
                    + counts["fallback_tokens"]
                    + counts["bonus_tokens"]
                    == 1023,
                    "MTP coverage after the first token",
                )


def points(bundle, rows):
    result = []
    for row in rows:
        if row["case_id"] != SHORT:
            continue
        values = derive(row)
        request = row["requests"][0]
        require(values["generation_tps"] is not None, "Positive generation duration")
        result.append(
            {
                "engine": row["engine"],
                "mtp": row["mtp_enabled"],
                "visit": row["visit"],
                "input_tokens": request["actual_input"],
                "output_tokens": request["actual_output"],
                "generation_intervals": request["actual_output"] - 1,
                "generation_tps": values["generation_tps"],
                "loaded_seconds": values["total_ns"] / NS,
                "generation_ns": values["generation_ns"],
                "total_ns": values["total_ns"],
                "reset_ns": row["reset_ns"],
                "draft_depth": row["draft_depth"],
                "verification_steps": request["mtp"]["verification_steps"],
                "draft_tokens_proposed": request["mtp"]["draft_tokens_proposed"],
                "draft_tokens_accepted": request["mtp"]["draft_tokens_accepted"],
                "fallback_tokens": request["mtp"]["fallback_tokens"],
                "bonus_tokens": request["mtp"]["bonus_tokens"],
                "status": STATUS,
                "device": bundle.m["hardware"]["device"],
                "model": bundle.m["model"]["name"],
                "quantization": bundle.m["model"]["quantization"],
                "scope": row["scope"],
                "context_capacity": request["context_capacity"],
                "case_id": row["case_id"],
                "experiment_id": PILOT,
                "manifest_sha256": bundle.sha,
                "run_id": row["run_id"],
                "trial_id": row["trial_id"],
                "revision": row["revision"],
                "build_sha256": row["build_sha256"],
            }
        )
    return result


def draw(bundle, data, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    ink, muted, rule = "#152e42", "#445f73", "#dce5ec"
    fig = Figure(figsize=(15, 8), facecolor="white", dpi=160)
    left, right = 0.045, 0.96
    fig.text(left, 0.925, STATUS, size=14, weight="bold", color="#97400c")
    fig.text(
        left,
        0.85,
        "OmniCoder-9B Q8_0 on Apple M5 Pro",
        size=27,
        weight="bold",
        color=ink,
    )
    fig.text(
        left,
        0.793,
        "10K input tokens   ·   1,024 generated tokens   ·   1,023 generation intervals",
        size=16,
        color=muted,
    )
    labels, generation, loaded = fig.subplots(
        1, 3, gridspec_kw={"width_ratios": [1.02, 1.08, 1.08]}
    )
    fig.subplots_adjust(left=left, right=right, top=0.68, bottom=0.15, wspace=0.12)
    y = [i + 0.5 * (i // 2) for i in range(len(data))]
    engines = bundle.m["engines"]
    colors = [engines[p["engine"]]["color"] for p in data]
    for ax in (labels, generation, loaded):
        ax.set_ylim(y[-1] + 0.8, -0.8)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        for i in (1, 3, 5):
            ax.axhline((y[i] + y[i + 1]) / 2, color=rule, linewidth=0.8)
    labels.set_xticks([])
    labels.set_xlim(0, 1)

    def title(ax, x, text):
        ax.text(
            x, 1.035, text, transform=ax.transAxes, size=14, weight="bold", color=ink
        )

    title(labels, 0, "Engine")
    title(labels, 0.57, "MTP")
    title(labels, 0.8, "Visit")
    for i, point in enumerate(data):
        if i % 2 == 0:
            center = (y[i] + y[i + 1]) / 2
            name = "Stock llama.cpp" if point["engine"].startswith("llama") else "LWIE"
            labels.text(
                0, center, name, size=14, va="center", color=colors[i], weight="bold"
            )
            labels.text(
                0.57,
                center,
                "On" if point["mtp"] else "Off",
                size=14,
                va="center",
                color=ink,
            )
        labels.text(
            0.8, y[i], point["visit"].title(), size=13, va="center", color=muted
        )

    for ax, key, heading in (
        (generation, "generation_tps", "Generation (tok/s)"),
        (loaded, "loaded_seconds", "Loaded end-to-end time (s)"),
    ):
        title(ax, 0, heading)
        values = [point[key] for point in data]
        ax.set_xlim(0, 1.23 * max(values))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", length=0, labelsize=11, colors=muted)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=rule, linewidth=0.8)
        bars = ax.barh(y, values, height=0.56, color=colors)
        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=6,
            fontsize=12,
            weight="bold",
            color=ink,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
        )
    fig.text(
        left,
        0.048,
        "Both visits use loaded weights. End-to-end time includes the prompt and delivery. The reset visit includes native reset and full prompt replay.",
        size=12,
        color=muted,
    )
    fig.savefig(path)


def preview(work):
    bundle, rows = load_pilot(work)
    data = points(bundle, rows)
    dest = work / "preview"
    dest.mkdir(exist_ok=True)
    draw(bundle, data, dest / "pilot-10k.png")
    with (dest / "pilot-10k.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    preview(Path(sys.argv[1]))

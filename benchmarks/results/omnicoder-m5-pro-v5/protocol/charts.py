"""The charts of the report. Blue is llama.cpp and orange is LWIE everywhere. Dashes and pale bars mark its adaptive MTP."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cases import CASES, DEFAULT, LWIE, LWIE_MTP, STOCK, STOCK_MTP  # noqa: E402
from results import name_of, uses_adaptive  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "lwie", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9fb0c0", "xtick.color": "#344d63", "ytick.color": "#344d63", "axes.labelcolor": "#344d63"})
BLUE, ORANGE, INK, SOFT = "#006a96", "#b74b09", "#182738", "#344d63"
LOOK = {STOCK: (BLUE, "-", "o"), STOCK_MTP: (BLUE, "-", "o"), LWIE: (ORANGE, "-", "s"), LWIE_MTP: (ORANGE, "-", "s"), DEFAULT: (ORANGE, "--", "D")}
PANELS = (("MTP off", (STOCK, LWIE)), ("MTP on", (STOCK_MTP, LWIE_MTP, DEFAULT)))
# What a reader sees above a panel. The CSV files keep the short names.
HEADS = {"MTP off": "Without MTP", "MTP on": "With MTP (multi-token prediction)"}
GIB = 2**30
# Name, title, metric, unit, divisor, cases on the axis, axis
LENGTHS = [c for c in CASES if c.group in ("sweep", "long")]
SCALE = [c for c in CASES if c.group == "scale"]
PAIR = [c for c in CASES if c.group == "pair"]
PROSE = [c for c in CASES if c.group == "prose"]
KINDS = [next(c for c in CASES if c.kind == kind and c.tokens == 10_000 and c.capacity == 131_072) for kind in ("code", "prose", "conversation")]
INPUT, ASKED = "Input tokens (K)", "Requests at once, 10K each"
LINES = (
    ("generation", "Generation speed", "generation_tps", "Tokens per second", 1, LENGTHS, INPUT),
    ("prefill", "Prefill speed", "prefill_tps", "Tokens per second", 1, LENGTHS, INPUT),
    ("speedup", "Full-request speedup", "speedup", "Speed, llama.cpp without MTP = 1", 1, LENGTHS, INPUT),
    ("throughput", "End-to-end throughput", "requests_hour", "Completed requests per hour", 1, LENGTHS, INPUT),
    ("several-generation", "Several requests, total generation", "generation_tps", "Tokens per second", 1, SCALE, ASKED),
    ("several-throughput", "Several requests, end-to-end throughput", "requests_hour", "Completed requests per hour", 1, SCALE, ASKED),
    ("memory-prompt", "Memory while the prompt is read, peak", "prompt_peak", "Wired memory (GiB)", GIB, LENGTHS, INPUT),
    ("memory-reply", "Memory while the reply is written, peak", "reply_peak", "Wired memory (GiB)", GIB, LENGTHS, INPUT),
    ("several-memory", "Several requests, peak memory of the reply", "reply_peak", "Wired memory (GiB)", GIB, SCALE, ASKED),
)
# The charts of the front page: one setting of a line chart alone. Name, line chart and panel
SINGLES = (("prefill-mtp-off", "prefill", 0), ("generation-mtp-on", "generation", 1), ("speedup-mtp-off", "speedup", 0), ("speedup-mtp-on", "speedup", 1))
# What each of them needs to be read alone
DRAFTS = "Multi-token prediction (MTP) guesses the next tokens, called drafts, and checks them in one pass.\nllama.cpp and LWIE with 4 drafts guess the same number each time. Adaptive MTP lets LWIE choose the number."
ALONE = {
    "prefill-mtp-off": "Prefill is the reading of the prompt before the first token. Multi-token prediction (MTP) is off in both engines.",
    "generation-mtp-on": DRAFTS,
    "speedup-mtp-off": "Whole request: the prompt and a reply of 1,024 tokens. Multi-token prediction (MTP) is off in both engines.",
    "speedup-mtp-on": DRAFTS,
}
BARS = (
    ("pair-generation", "Two 50K requests at once, total generation", "generation_tps", "Tokens per second", 1, PAIR, "Requests at once, 50K each", PANELS),
    ("pair-prefill", "Two 50K requests at once, prefill", "prefill_tps", "Tokens per second", 1, PAIR, "Requests at once, 50K each", PANELS),
    ("texts-generation", "Generation speed by kind of text", "generation_tps", "Tokens per second", 1, KINDS, "One request of 10K", PANELS[1:]),
    ("prose-generation", "Several requests of prose, total generation", "generation_tps", "Tokens per second", 1, PROSE, "Requests at once, 10K of prose each", PANELS[1:]),
    ("prose-throughput", "Several requests of prose, end-to-end throughput", "requests_hour", "Completed requests per hour", 1, PROSE, "Requests at once, 10K of prose each", PANELS[1:]),
    ("acceptance", "Accepted drafts per verification", "accepted_per_verification", "Drafts, at most 4", 1, KINDS, "One request of 10K", PANELS[1:]),
)


def number(value):
    return f"{value:,.0f}" if value >= 1000 else f"{value:.1f}" if value >= 100 else f"{value:.2f}"


def place(case, axis):
    return case.tokens // 1000 if axis == INPUT else case.lanes if case.group != "text" and axis != "One request of 10K" else case.kind


def legend_of(arm, cases):
    """The name in the legend and the look of an arm."""
    adaptive = uses_adaptive(arm, cases[0].single)
    return name_of(arm, cases[0].single) + (" (its default)" if arm == DEFAULT else ""), LOOK[DEFAULT if adaptive else arm], adaptive


def points(index, cases, axis, arm, metric, scale):
    """The plotted values: place, middle, lowest and highest round."""
    found = [(place(c, axis), index.stat(c.name, arm, metric)) for c in cases]
    return [(x, *(s[k] / scale for k in ("middle", "low", "high")), s["n"]) for x, s in found if s]


def frame(title, summary, panels):
    fig, axs = plt.subplots(1, panels, figsize=(12.5 if panels > 1 else 9, 5.4), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.075 if panels > 1 else 0.1, right=0.975, top=0.77, bottom=0.21, wspace=0.09)
    fig.text(0.03, 0.925, title, weight="bold", fontsize=17, color=INK)
    fig.text(0.03, 0.87, f"OmniCoder-9B Q8_0 · Mac mini, M5 Pro · LWIE {summary['version']}, llama.cpp 7b923e60 · {summary['rounds']} rounds, {summary['dates'][0]}"
             + (" · SYNTHETIC" if summary["synthetic"] else ""), fontsize=10, color=SOFT)
    return fig, axs[0]


def close(fig, axs, axis, unit, name, out, rows):
    for ax in axs:
        ax.set_xlabel(axis, labelpad=8)
        ax.grid(axis="y", color="#dce4ec", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axs[0].set_ylabel(unit)
    # Each panel has its own legend, because the same engine runs with other settings in each.
    for ax in axs:
        box = ax.get_position()
        names = ax.get_legend_handles_labels()[1]
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(names), frameon=False, bbox_to_anchor=((box.x0 + box.x1) / 2, 0.005),
                   fontsize=10 if len(axs) == 1 else 8.5, columnspacing=1.1, handletextpad=0.5, handlelength=2.0)
    for ext in ("svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=140, facecolor="white", metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["panel", "arm", "x", "value", "lowest", "highest", "rounds"])
        writer.writerows(rows)


def apart(ends, gap):
    """Move the labels at the end of the lines until none covers another."""
    ends = sorted(ends)
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    return ends


def line(index, summary, spec, out, panels=PANELS, note=""):
    name, title, metric, unit, scale, cases, axis = spec
    fig, axs = frame(title, summary, len(panels))
    rows, top, low = [], 0, 1e99
    drawn = []
    for ax, (panel, arms) in zip(axs, panels):
        ends = []
        for arm in arms:
            seen = points(index, cases, axis, arm, metric, scale)
            if not seen:
                continue
            label, (color, dash, mark), adaptive = legend_of(arm, cases)
            xs, ys = [p[0] for p in seen], [p[1] for p in seen]
            ax.plot(xs, ys, dash, color=color, lw=2, marker=mark, ms=6 if adaptive else 7, mec="white", mew=1, mfc=color, label=label, zorder=3)
            ax.vlines(xs, [p[2] for p in seen], [p[3] for p in seen], color=color, lw=1.5, alpha=0.7)
            top, low = max(top, *(p[3] for p in seen)), min(low, *(p[2] for p in seen))
            ends.append([ys[-1], xs[-1], number(ys[-1])])
            rows += [[panel, arm, *p] for p in seen]
        drawn.append((ax, ends))
        ax.set_title(note or HEADS[panel], fontsize=9.5 if note else 11.5, loc="left", color=SOFT if note else INK)
        ax.set_xticks(sorted({place(c, axis) for c in cases}))
    # Memory differs by a few percent, so its axis does not start at zero, and says so.
    floor = int(low) - 1 if scale == GIB else 0
    axs[0].set_ylim(floor, top + (top - floor) * 0.08)
    if floor:
        fig.text(0.975, 0.87, f"The axis starts at {floor} GiB", fontsize=9.5, color=SOFT, ha="right")
    for ax, ends in drawn:
        width = max(p.lanes if axis == ASKED else p.tokens // 1000 for p in cases)
        ax.set_xlim(right=width * 1.1)
        for y, x, text in apart(ends, (top - floor) * 0.05):
            ax.text(x + width * 0.018, y, text, va="center", fontsize=9.5, color=INK)
    close(fig, axs, axis, unit, name, out, rows)


def bar(index, summary, spec, out):
    name, title, metric, unit, scale, cases, axis, panels = spec
    fig, axs = frame(title, summary, len(panels))
    rows, top = [], 0
    for ax, (panel, arms) in zip(axs, panels):
        used = [arm for arm in arms if points(index, cases, axis, arm, metric, scale)]
        width = 0.8 / len(used)
        for i, arm in enumerate(used):
            seen = points(index, cases, axis, arm, metric, scale)
            spots = {place(c, axis): k for k, c in enumerate(cases)}
            xs = [spots[p[0]] + (i - (len(used) - 1) / 2) * width for p in seen]
            label, look, adaptive = legend_of(arm, cases)
            bars = ax.bar(xs, [p[1] for p in seen], width=width * 0.94, color="#eba476" if adaptive else look[0], label=label)
            ax.bar_label(bars, [number(p[1]) for p in seen], padding=5, fontsize=10, color=INK)
            ax.vlines(xs, [p[2] for p in seen], [p[3] for p in seen], color=INK, lw=1.2)
            top = max(top, *(p[3] for p in seen))
            rows += [[panel, arm, *p] for p in seen]
        labels = [place(c, axis) for c in cases]
        if name == "acceptance":
            shared = {c.kind: index.rows[c.name, LWIE_MTP, "first"].get("shared_tokens") for c in cases}
            labels = [f"{k}\n(first {shared[k]} tokens)" if shared[k] else k for k in labels]
        ax.set_xticks(range(len(cases)), labels)
        ax.set_title(HEADS[panel], fontsize=11.5, loc="left", color=INK)
    axs[0].set_ylim(0, top * 1.12)
    close(fig, axs, axis, unit, name, out, rows)


def single_title(whole, panel):
    title = next(s[1] for s in LINES if s[0] == whole)
    return f"{title} {'with' if panel else 'without'} MTP"


def draw(summary, out):
    from results import Index

    out.mkdir(parents=True)
    index = Index(summary)
    for spec in LINES:
        line(index, summary, spec, out)
    for name, whole, panel in SINGLES:
        spec = next(s for s in LINES if s[0] == whole)
        line(index, summary, (name, single_title(whole, panel), *spec[2:]), out, PANELS[panel:panel + 1], ALONE[name])
    for spec in BARS:
        bar(index, summary, spec, out)

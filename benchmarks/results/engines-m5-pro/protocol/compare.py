"""The report of the four engines: reads the published values of the three studies and draws them together.

    python -B compare.py            # figures and report.md of this study

It measures nothing. Every value comes from the data of a closed report, named in SOURCES."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STUDY = Path(__file__).resolve().parent.parent
RESULTS = STUDY.parent
# The folder of each study. A newer series of an engine changes its line here alone.
SOURCES = {"llama": "omnicoder-m5-pro-v5", "omlx": "omnicoder-omlx-m5-pro", "splash": "qwen4-beside-splash-v2"}
# The study whose LWIE stands in the charts of Qwen3.5: the newest measured version.
NEWEST = "omlx"

LLAMA, OMLX, SPLASH, LWIE, LWIE4 = "llama.cpp", "oMLX", "Splash", "LWIE", "LWIE, Qwen4"
BLUE, GREEN, VIOLET, ORANGE, INK, SOFT, GRID = "#006a96", "#2f7d4f", "#6b4fa0", "#b74b09", "#182738", "#344d63", "#dce4ec"
# Colour, dash and mark. Solid lines run OmniCoder-9B, the Qwen3.5 model, and dashed ones Qwen4-35B-A3B.
LOOK = {LLAMA: (BLUE, "-", "o"), OMLX: (GREEN, "-", "^"), LWIE: (ORANGE, "-", "s"), SPLASH: (VIOLET, "--", "v"), LWIE4: (ORANGE, "--", "D")}
MODEL3, MODEL4 = "OmniCoder-9B, 8 bits (Qwen3.5)", "Qwen4-35B-A3B, UD-IQ4_XS"
PLAIN, DRAFTS = "Without drafts", "With drafts"
GIB = 2**30
# Key, name, column of the Qwen3.5 studies, divisor, unit, True if higher is better, name of the Splash charts
METRICS = (
    ("generation", "Generation speed", "generation_tps", 1, "tokens/s", True, "generation"),
    ("first-token", "Time to first token", "ttft_ns", 1e9, "s", False, "first-token"),
    ("request", "Whole request", "total_ns", 1e9, "s", False, "request"),
)
# How a chart shows a measure, so that higher is better in every chart of speed: title and unit.
SHOWN = {
    "generation": ("Generation speed", "Tokens per second"),
    "first-token": ("Prompt reading speed", "Prompt tokens per second, up to the first token"),
    "request": ("Whole requests per hour", "Requests per hour, each with a reply of 1,024 tokens"),
}
NOMINAL = {"code-64": 64, "code-256": 256, "code-1k": 1024, "code-4k": 4000, "code-32k": 32000, "code-100k": 100000, "code-129k": 129000}


def shown(metric, stat, tokens):
    """The value of a chart: a time becomes a rate. `stat` is middle, lowest, highest."""
    if metric[0] == "first-token":
        return tuple(tokens / stat[k] for k in (0, 2, 1))
    if metric[0] == "request":
        return tuple(3600 / stat[k] for k in (0, 2, 1))
    return tuple(stat)


def gain(metric, percent):
    """A change of a time, in percent, as the change of its rate."""
    return percent if metric[5] else 100 * (100 / (100 + percent) - 1)


MEMORY = (
    ("memory-prompt", "Memory while the prompt is read, peak", "prompt_peak", GIB, "GiB", False, None),
    ("memory-reply", "Memory while the reply is written, peak", "reply_peak", GIB, "GiB", False, None),
)
# The arms of the Qwen3.5 studies behind each line: without drafts, with drafts.
ARMS = {LLAMA: ("llama", "llama-mtp"), LWIE: ("lwie", "lwie-default")}
LIMITS = {PLAIN: ("omlx", "omlx-wide"), DRAFTS: ("omlx-mtp", "omlx-wide-mtp")}
KINDS = {"text-prose-10000-x1": "10K prose", "text-conversation-10000-x1": "10K conversation"}
# The groups of the Splash study, in the order of its report. `edit` stands apart there and here.
GROUPS = (
    ("short-sampled", "Short prompts, temperature 1.0"), ("short-greedy", "Short prompts, temperature 0"),
    ("length-short", "New texts of 64 to 1,024 tokens"), ("length-long", "New texts of 4,000 to 129,000 tokens"),
    ("second-turn", "Second turn of a conversation"),
    ("edit-sampled", "Replies that repeat the request, temperature 1.0"), ("edit-greedy", "Replies that repeat the request, temperature 0"),
)
APART = ("edit-sampled", "edit-greedy")
THOUSANDS = {"code-4k": 4, "code-32k": 32, "code-100k": 100, "code-129k": 129}

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "lwie", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9fb0c0", "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT})


def number(value):
    return f"{value:,.0f}" if value >= 1000 else f"{value:.1f}" if value >= 100 else f"{value:.2f}" if value >= 1 else f"{value:.3f}"


def change(ours, theirs):
    return 100 * (ours / theirs - 1)


def label_of(case):
    """`sweep-code-10000-x1` is 10K."""
    return KINDS.get(case) or f"{int(case.split('-')[2]) // 1000}K"


class Cells:
    """The values of a Qwen3.5 study: one request at a time, the first visit of a process."""

    def __init__(self, folder):
        self.folder = folder
        self.summary = json.loads((folder / "data/results/summary.json").read_text())
        self.rows = {}
        with (folder / "data/results/cells.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                single = row["case"].split("-")[0] in ("sweep", "long", "text")
                if single and row.get("visit", "first") == "first" and int(row["rounds"]):
                    self.rows[row["case"], row["arm"]] = row

    def stat(self, case, arm, column, scale=1):
        """Middle, lowest and highest round, or None."""
        row = self.rows.get((case, arm))
        if not row or not row.get(f"{column}_middle"):
            return None
        return tuple(float(row[f"{column}_{k}"]) / scale for k in ("middle", "low", "high"))

    def better(self, case, setting, column, scale, higher):
        """oMLX has two memory limits. Its value is the better one of the two, as in its own report."""
        found = [s for s in (self.stat(case, arm, column, scale) for arm in LIMITS[setting]) if s]
        return (max if higher else min)(found, key=lambda s: s[0]) if found else None

    def cases(self):
        seen = {case for case, _ in self.rows}
        return sorted((c for c in seen if c not in KINDS), key=lambda c: int(c.split("-")[2])) + [c for c in KINDS if c in seen]


def splash(folder):
    """The published points of the Splash study: {(measure, group): {prompt: {engine: (median, lowest, highest)}}}."""
    found = {}
    for path in sorted((folder / "charts").glob("*.csv")):
        measure = next(m for m in ("first-token", "generation", "request", "memory", "wired") if path.stem.startswith(m + "-"))
        points = found.setdefault((measure, path.stem[len(measure) + 1:]), {})
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                engine = LWIE4 if row["engine"] == "LWIE" else SPLASH
                points.setdefault(row["prompt"], {})[engine] = tuple(float(row[k]) for k in ("median", "lowest_process", "highest_process"))
    return found


class Data:
    def __init__(self, results=RESULTS, sources=SOURCES, newest=NEWEST):
        self.sources = sources
        self.llama, self.omlx = Cells(results / sources["llama"]), Cells(results / sources["omlx"])
        self.ours = self.omlx if newest == "omlx" else self.llama
        self.splash = splash(results / sources["splash"])

    def value(self, engine, case, setting, metric):
        """One engine at one case of Qwen3.5."""
        _, _, column, scale, _, higher, _ = metric
        if engine == OMLX:
            return self.omlx.better(case, setting, column, scale, higher)
        study = self.ours if engine == LWIE else self.llama
        return study.stat(case, ARMS[engine][setting == DRAFTS], column, scale)

    def cases(self):
        return [c for c in self.ours.cases() if c in self.llama.cases() or c in self.omlx.cases()]

    def lengths(self):
        return [c for c in self.cases() if c not in KINDS]

    def leads(self, metric, setting):
        """LWIE's change against each rival at each case of Qwen3.5, in percent."""
        out = {}
        for case in self.cases():
            ours = self.value(LWIE, case, setting, metric)
            for rival in (LLAMA, OMLX):
                theirs = self.value(rival, case, setting, metric)
                if ours and theirs:
                    out[case, rival] = change(ours[0], theirs[0])
        return out

    def leads4(self, measure, groups=None):
        """The same against Splash, at each prompt of each group."""
        return {(group, prompt): change(pair[LWIE4][0], pair[SPLASH][0]) for (m, group), points in self.splash.items()
                if m == measure and (groups is None or group in groups) for prompt, pair in points.items()}

    def widest(self, metric):
        """Where LWIE's lead is largest: the Qwen3.5 length whose smaller lead over llama.cpp and oMLX is the largest, and the Qwen4 prompt. Replies that repeat the request stay apart."""
        sign = 1 if metric[5] else -1
        leads = self.leads(metric, DRAFTS)
        both = [c for c in self.lengths() if (c, LLAMA) in leads and (c, OMLX) in leads]
        case = max(both, key=lambda c: min(sign * leads[c, LLAMA], sign * leads[c, OMLX]))
        ordinary = [g for g, _ in GROUPS if g not in APART]
        four = {k: v for k, v in self.leads4(metric[6], ordinary).items() if metric[0] != "first-token" or k[1] in NOMINAL}
        return case, max(four, key=lambda k: sign * four[k])


def frame(title, note, panels, heads, width=12.5, sharey=False):
    fig, axs = plt.subplots(1, panels, figsize=(width, 5.6), squeeze=False, sharey=sharey)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.76, bottom=0.2, wspace=0.09 if sharey else 0.17)
    fig.text(0.03, 0.93, title, weight="bold", fontsize=17, color=INK)
    fig.text(0.03, 0.875, note, fontsize=10, color=SOFT)
    for ax, head in zip(axs[0], heads):
        ax.set_title(head, fontsize=11.5, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    return fig, axs[0]


def save(fig, out, name, head, rows):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=140, facecolor="white", metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(head)
        writer.writerows(rows)


def legend(fig, ax, columns=None):
    box = ax.get_position()
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=columns or len(names), frameon=False, bbox_to_anchor=((box.x0 + box.x1) / 2, 0.005),
               fontsize=9, columnspacing=1.1, handletextpad=0.5, handlelength=2.4)


def versions(data):
    return f"Mac mini, M5 Pro, 24 GiB · LWIE {data.ours.summary['version']} on Qwen3.5 · replies of 1,024 tokens, one request at a time"


NOTE = "Higher is better. Solid: OmniCoder-9B in 8 bits (llama.cpp, oMLX, LWIE). Dashed: Qwen4-35B-A3B (Splash, LWIE). Mac mini, M5 Pro, 24 GiB."


def series(data, metric, setting):
    """The lines of a chart by length: engine, then (thousands of tokens, middle, lowest, highest)."""
    lines = {}
    for engine in (LLAMA, OMLX, LWIE):
        points = [(int(c.split("-")[2]) // 1000, data.value(engine, c, setting, metric)) for c in data.lengths()]
        lines[engine] = [(x, *(shown(metric, v, x * 1000) if metric[6] else v)) for x, v in points if v]
    if setting == DRAFTS and metric[6]:
        long = data.splash.get((metric[6], "length-long"), {})
        for engine in (SPLASH, LWIE4):
            lines[engine] = [(THOUSANDS[p], *shown(metric, pair[engine], NOMINAL[p])) for p, pair in long.items()]
    return {k: v for k, v in lines.items() if v}


def named(engine, setting):
    if engine in (SPLASH, LWIE4):
        return f"{engine.split(',')[0]} · Qwen4-35B-A3B"
    drafts = {LLAMA: "MTP, 4 drafts", OMLX: "adaptive MTP", LWIE: "adaptive MTP"}[engine]
    return f"{engine} · OmniCoder-9B · {drafts}" if setting == DRAFTS else engine


def by_length(data, metric, out, name=None, title=None, settings=(PLAIN, DRAFTS)):
    key, words, _, _, unit, higher, _ = metric
    if metric[6]:
        words, unit = SHOWN[key]
    note = NOTE if metric[6] else "OmniCoder-9B in 8 bits · Mac mini, M5 Pro, 24 GiB · lower is better · the axis does not start at zero"
    fig, axs = frame(title or f"{words} by prompt length", note, len(settings),
                     [f"{s}{'' if s == DRAFTS else ', Qwen3.5 alone'}" if len(settings) > 1 else "Every engine with its drafts on" for s in settings],
                     width=12.5 if len(settings) > 1 else 10.5)
    rows = []
    for ax, setting in zip(axs, settings):
        ends, top = [], 0
        for engine, points in series(data, metric, setting).items():
            color, dash, mark = LOOK[engine]
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            ax.plot(xs, ys, dash, color=color, lw=2, marker=mark, ms=6.5, mec="white", mew=1, mfc=color, label=named(engine, setting), zorder=3)
            ax.vlines(xs, [p[2] for p in points], [p[3] for p in points], color=color, lw=1.5, alpha=0.7)
            ends.append([ys[-1], xs[-1], number(ys[-1])])
            top = max(top, *(p[3] for p in points))
            rows += [[setting, engine, *p] for p in points]
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + (top if unit != "GiB" else 6) * 0.045)
        for y, x, text in ends:
            ax.text(x + 2.5, y, text, va="center", fontsize=9.5, color=INK)
        floor = 0
        if unit == "GiB":
            floor = int(min(r[4] for r in rows)) - 1
        ax.set_ylim(floor, top + (top - floor) * 0.1)
        ax.set_xlim(0, 146)
        ax.set_xticks(range(10, 131, 10))
        ax.set_xlabel("Prompt tokens (K)", labelpad=8)
        ax.set_ylabel(unit if unit != "GiB" else "Wired memory above the level before the process (GiB)")
        legend(fig, ax, 3 if setting == DRAFTS else None)
    save(fig, out, name or f"{key}-by-length", ["setting", "engine", "prompt_k", "value", "lowest", "highest"], rows)


def lead_by_length(data, out):
    """LWIE's change against each rival, with drafts: one panel for each measure."""
    fig, axs = frame("LWIE’s lead over each engine by prompt length",
                     "How much faster LWIE is, higher is better. With drafts. Against llama.cpp and oMLX on OmniCoder-9B in 8 bits, against Splash on Qwen4-35B-A3B, the same model in both engines.",
                     3, [SHOWN[m[0]][0] for m in METRICS], width=14)
    rows = []
    for ax, metric in zip(axs, METRICS):
        leads = data.leads(metric, DRAFTS)
        lines = {rival: [(int(c.split("-")[2]) // 1000, gain(metric, leads[c, rival])) for c in data.lengths() if (c, rival) in leads] for rival in (LLAMA, OMLX)}
        four = data.leads4(metric[6], ("length-long",))
        lines[SPLASH] = [(THOUSANDS[p], gain(metric, v)) for (_, p), v in four.items()]
        for rival, points in lines.items():
            color, dash, mark = LOOK[rival]
            ax.plot(*zip(*points), dash, color=color, lw=2, marker=mark, ms=6.5, mec="white", mew=1, label=f"LWIE over {rival}", zorder=3)
            ax.text(points[-1][0] + 3, points[-1][1], f"{points[-1][1]:+.0f}%", va="center", fontsize=9.5, color=INK)
            rows += [[metric[0], rival, *p] for p in points]
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 150)
        ax.set_xticks(range(10, 131, 20))
        ax.set_xlabel("Prompt tokens (K)", labelpad=8)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    axs[0].set_ylabel("LWIE faster than the other engine by")
    legend(fig, axs[1])
    save(fig, out, "lead-by-length", ["measure", "rival", "prompt_k", "change_percent"], rows)


def headline(data, metric, out):
    """The four engines at the point where LWIE's lead is largest, each model in its panel."""
    key, words, _, _, unit, higher, measure = metric
    case, (group, prompt) = data.widest(metric)
    words, unit = SHOWN[key]
    three = [(e, shown(metric, data.value(e, case, DRAFTS, metric), int(case.split("-")[2]))) for e in (LLAMA, OMLX, LWIE)]
    pair = data.splash[measure, group][prompt]
    four = [(e, shown(metric, pair[e], NOMINAL.get(prompt))) for e in (SPLASH, LWIE4)]
    tokens = prompt.split("-")[1] if "-" in prompt else prompt
    places = {"64": "64", "256": "256", "1k": "1,024", "4k": "4,000", "32k": "32,000", "100k": "100,000", "129k": "129,000"}
    where4 = f"prompt of {places[tokens]} tokens" if tokens in places else f"short prompt, `{prompt}`"
    fig, axs = frame(f"{words}: LWIE beside llama.cpp, oMLX and Splash",
                     f"Mac mini, M5 Pro, 24 GiB · with drafts · the point of each model where LWIE’s lead is largest · higher is better",
                     2, [f"{MODEL3} · prompt of {label_of(case)} tokens", f"{MODEL4} · {where4}"], width=12.5)
    rows = []
    for ax, bars, model in ((axs[0], three, MODEL3), (axs[1], four, MODEL4)):
        ours = bars[-1][1][0]
        for i, (engine, (middle, low, high)) in enumerate(bars):
            mine = engine in (LWIE, LWIE4)
            ax.bar(i, middle, width=0.62, color=LOOK[engine][0], zorder=2)
            ax.vlines(i, low, high, color=INK, lw=1.2, zorder=3)
            text = number(middle)
            if mine:
                gains = [f"{change(ours, v[0]):+.0f}% over {e}" for e, v in bars[:-1]]
                text += "\n" + "\n".join(gains)
            ax.text(i, high + max(b[1][2] for b in bars) * 0.02, text, ha="center", va="bottom", fontsize=11 if mine else 10.5, color=INK, weight="bold" if mine else "normal")
            rows.append([model, case if model == MODEL3 else prompt, engine.split(",")[0], middle, low, high])
        ax.set_xticks(range(len(bars)), [e.split(",")[0] for e, _ in bars], fontsize=12)
        for tick, (engine, _) in zip(ax.get_xticklabels(), bars):
            tick.set_color(INK)
            tick.set_weight("bold" if engine in (LWIE, LWIE4) else "normal")
        ax.set_xlim(-0.6, len(bars) - 0.4)
        ax.set_ylim(0, max(b[1][2] for b in bars) * 1.3)
        ax.set_ylabel(unit, fontsize=9)
    fig.text(0.03, 0.035, "llama.cpp and oMLX ran OmniCoder-9B and Splash ran Qwen4-35B-A3B. LWIE ran both, and stands beside each engine with the same model.", fontsize=9.5, color=SOFT)
    fig.subplots_adjust(bottom=0.17)
    save(fig, out, f"lead-{key}", ["model", "prompt", "engine", "value", "lowest", "highest"], rows)
    return case, group, prompt


def texts(data, out):
    """Generation by kind of text: 10K of code, prose and conversation on Qwen3.5, short prompts on Qwen4."""
    metric = METRICS[0]
    fig, axs = frame("Generation speed by kind of text", "With drafts · tokens per second, higher is better · temperature 0", 2,
                     [f"{MODEL3} · prompts of 10K", f"{MODEL4} · short prompts"])
    rows = []
    kinds = [("sweep-code-10000-x1", "code"), ("text-prose-10000-x1", "prose"), ("text-conversation-10000-x1", "conversation")]
    short = data.splash["generation", "short-greedy"]
    sets = ((axs[0], (LLAMA, OMLX, LWIE), [(name, {e: data.value(e, case, DRAFTS, metric) for e in (LLAMA, OMLX, LWIE)}) for case, name in kinds]),
            (axs[1], (SPLASH, LWIE4), [(name, short[name]) for name in short]))
    for ax, engines, groups in sets:
        width = 0.8 / len(engines)
        for i, engine in enumerate(engines):
            xs = [k + (i - (len(engines) - 1) / 2) * width for k in range(len(groups))]
            values = [g[1][engine] for g in groups]
            bars = ax.bar(xs, [v[0] for v in values], width=width * 0.94, color=LOOK[engine][0], label=named(engine, DRAFTS))
            ax.bar_label(bars, [number(v[0]) for v in values], padding=5, fontsize=9.5, color=INK)
            ax.vlines(xs, [v[1] for v in values], [v[2] for v in values], color=INK, lw=1.2)
            rows += [[engine, g[0], *v] for g, v in zip(groups, values)]
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_ylim(0, max(g[1][e][2] for g in groups for e in engines) * 1.12)
        legend(fig, ax)
    axs[0].set_ylabel("Tokens per second")
    save(fig, out, "texts-generation", ["engine", "text", "value", "lowest", "highest"], rows)


def draw(data, out):
    chosen = {m[0]: headline(data, m, out) for m in METRICS}
    for metric in METRICS:
        by_length(data, metric, out, settings=(DRAFTS,))
    lead_by_length(data, out)
    for metric in MEMORY:
        by_length(data, metric, out, title=metric[1] + ", Qwen3.5", settings=(DRAFTS,))
    texts(data, out)
    return chosen


def cell(stat, ours=None):
    if not stat:
        return ""
    return number(stat[0]) + (f" ({change(ours[0], stat[0]):+.1f}%)" if ours else "")


def tables3(data, metrics):
    """One table for each measure and setting: the three engines of Qwen3.5, and LWIE's change in parentheses beside each rival."""
    out = []
    for metric in metrics:
        for setting in (PLAIN, DRAFTS):
            rows = []
            for case in data.cases():
                ours = data.value(LWIE, case, setting, metric)
                rivals = [data.value(e, case, setting, metric) for e in (LLAMA, OMLX)]
                if ours and any(rivals):
                    rows.append(f"| {label_of(case)} | {cell(ours)} | {cell(rivals[0], ours)} | {cell(rivals[1], ours)} |")
            if rows:
                head = [named(e, setting) for e in (LWIE, LLAMA, OMLX)]
                out += [f"**{metric[1]} ({metric[4]}). {setting}**", "", f"| Prompt | {head[0]} | {head[1]} | {head[2]} |", "| --- | ---: | ---: | ---: |", *rows, ""]
    return out


def tables4(data):
    names = {"generation": "Generation (tokens/s)", "first-token": "First token (s)", "request": "Whole request (s)", "memory": "Peak of the process (GB)", "wired": "Wired memory of the Mac (GB)"}
    out = []
    for group, words in GROUPS:
        measures = [m for m in names if (m, group) in data.splash]
        prompts = list(data.splash[measures[0], group])
        out += [f"**{words}**", "", "| Prompt | " + " | ".join(f"LWIE · {names[m]} | Splash · {names[m]}" for m in measures) + " |",
                "| --- | " + " | ".join("---: | ---:" for _ in measures) + " |"]
        for prompt in prompts:
            cells = []
            for m in measures:
                pair = data.splash[m, group][prompt]
                cells += [number(pair[LWIE4][0]), cell(pair[SPLASH], pair[LWIE4])]
            out.append(f"| `{prompt}` | " + " | ".join(cells) + " |")
        out.append("")
    return out


def behind(data):
    """The comparisons of speed where LWIE's middle value is not the better one."""
    lost = []
    for metric in METRICS:
        sign = 1 if metric[5] else -1
        for setting in (PLAIN, DRAFTS):
            lost += [f"{label_of(c)}, {setting.lower()}, {metric[1].lower()}, against {r}: {v:+.1f}%" for (c, r), v in data.leads(metric, setting).items() if sign * v <= 0]
        lost += [f"`{p}` ({g}), {metric[1].lower()}, against Splash: {v:+.1f}%" for (g, p), v in data.leads4(metric[6]).items() if sign * v <= 0]
    count = sum(len(data.leads(m, s)) for m in METRICS for s in (PLAIN, DRAFTS)) + sum(len(data.leads4(m[6])) for m in METRICS)
    return count, lost


def figure(name, words):
    return [f"![{words}](figures/{name}.png)", "", f"[CSV](figures/{name}.csv) · [SVG](figures/{name}.svg)", ""]


def borrowed(folder, sub, names):
    """The charts of a study, shown from its own folder."""
    out = []
    for name, words in names:
        out += [f"![{words}](../{folder}/{sub}/{name}.png)", ""]
    return out


def source_charts(data):
    three = "data/results/figures"
    llama = [(p.stem, p.stem.replace("-", " ").capitalize()) for p in sorted((RESULTS / data.sources["llama"] / three).glob("*.png"))]
    omlx = [(p.stem, p.stem.replace("-", " ").capitalize()) for p in sorted((RESULTS / data.sources["omlx"] / three).glob("*.png"))]
    four = [(p.stem, p.stem.replace("-", " ").capitalize()) for p in sorted((RESULTS / data.sources["splash"] / "charts").glob("*.png"))]
    return (["### Beside llama.cpp", "", f"From the [report](../{data.sources['llama']}/report.md) of LWIE {data.llama.summary['version']}, with that version of LWIE in every chart.", "",
             *borrowed(data.sources["llama"], three, llama),
             "### Beside oMLX", "", f"From the [report](../{data.sources['omlx']}/report.md) of LWIE {data.omlx.summary['version']}.", "", *borrowed(data.sources["omlx"], three, omlx),
             "### Beside Splash", "", f"From the [report](../{data.sources['splash']}/report.md) of Qwen4.", "", *borrowed(data.sources["splash"], "charts", four)])


def numbered(lines):
    """Every figure gets its number and name above it, so that a reader can point at one."""
    out, count = [], 0
    for line in lines:
        if line.startswith("!["):
            count += 1
            out += [f"**Figure {count}. {line[2:line.index(']')]}**", ""]
        out.append(line)
    return out


def report(data, chosen):
    ours, old = data.ours.summary["version"], data.llama.summary["version"]
    count, lost = behind(data)
    rounds = data.omlx.summary["rounds"]
    text = [
        "# LWIE beside llama.cpp, oMLX and Splash", "",
        f"Four inference engines on one Mac mini with Apple M5 Pro and 24 GiB, macOS 27.2.1: LWIE, [llama.cpp](https://github.com/ggml-org/llama.cpp), [oMLX](https://github.com/jundot/omlx) and Splash. "
        "This report joins the values of the three closed comparisons of LWIE with each of them. It measures nothing itself.", "",
        "[Method](method.md) · [How to rebuild it](README.md#rebuild)", "",
        "**The engines ran different models.** llama.cpp and oMLX ran OmniCoder-9B in 8 bits, a model of the Qwen3.5 family. Splash ran Qwen4-35B-A3B. LWIE ran both. "
        "So a chart compares LWIE with llama.cpp and oMLX on one model and with Splash on the other, and the speeds of the two models stand in one chart only to be seen together. "
        "Solid lines are OmniCoder-9B and dashed lines are Qwen4.", "",
        "| Engine | Version | Model and weights | Drafts | Source of its values |", "| --- | --- | --- | --- | --- |",
        f"| LWIE on Qwen3.5 | {ours} | OmniCoder-9B, GGUF Q8_0 | Adaptive MTP, its default | [Comparison with oMLX](../{data.sources['omlx']}/report.md) |" if data.ours is data.omlx else
        f"| LWIE on Qwen3.5 | {ours} | OmniCoder-9B, GGUF Q8_0 | Adaptive MTP, its default | [Comparison with llama.cpp](../{data.sources['llama']}/report.md) |",
        f"| llama.cpp | `7b923e60` | OmniCoder-9B, GGUF Q8_0 | MTP with 4 drafts | [Comparison with llama.cpp](../{data.sources['llama']}/report.md), {data.llama.summary['rounds']} rounds |",
        f"| oMLX | {data.omlx.summary['omlx']} | OmniCoder-9B, MLX 8 bits | Its own adaptive MTP | [Comparison with oMLX](../{data.sources['omlx']}/report.md), {rounds['omlx'][0]} to {rounds['omlx'][1]} rounds |",
        f"| Splash | 1.9.1 | Qwen4-35B-A3B, UD-IQ4_XS | The draft of its own launch | [Comparison with Splash](../{data.sources['splash']}/report.md), 8 replies in 4 processes |",
        f"| LWIE on Qwen4 | 0.59.3-beta | Qwen4-35B-A3B, UD-IQ4_XS | DFlash2 | The same. [Its values stand for {ours}](../{data.sources['splash']}/report.md) |", "",
        "MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. Every reply has 1,024 tokens, and each engine answers one request at a time. "
        "The fan is at its maximum for every engine. Each value is the median of its rounds or replies, and its line joins the lowest and the highest.", "",
    ]
    if data.ours is not data.llama and ours != old:
        text += [f"LWIE on Qwen3.5 has its newest values everywhere, those of {ours}. llama.cpp was measured beside LWIE {old}, and its values are those of that series. "
                 "The [method](method.md#one-value-of-lwie-on-qwen35) states what differs between the two series.", ""]
    text += ["## Where LWIE's lead is largest", "",
             "With drafts in every engine, at the prompt of each model where the lead is largest. On Qwen3.5 that is the length with the largest lead over both llama.cpp and oMLX. "
             "Higher is better in every chart of speed: the charts show the time to the first token as the prompt tokens read in a second, and the time of the whole request as the requests finished in an hour. The tables have the times in seconds.", ""]
    for metric in METRICS[:2]:
        text += [f"### {SHOWN[metric[0]][0]}", "", *figure(f"lead-{metric[0]}", f"{SHOWN[metric[0]][0]}: LWIE beside llama.cpp, oMLX and Splash")]
    text += ["### Whole requests per hour", "", *figure("lead-request", "Whole requests per hour: LWIE beside llama.cpp, oMLX and Splash"),
             "## The four engines by prompt length", "",
             "Every engine with its drafts on: adaptive MTP in LWIE and oMLX and MTP with 4 drafts in llama.cpp on OmniCoder-9B, DFlash2 in LWIE and Splash's own draft on Qwen4. Coding prompts of 10K to 125K tokens on OmniCoder-9B, and new texts of 4,000 to 129,000 tokens on Qwen4. The [tables](#qwen35-in-numbers-lwie-llamacpp-and-omlx) have the values without drafts.", ""]
    for metric in METRICS:
        text += [f"### {SHOWN[metric[0]][0]}", "", *figure(f"{metric[0]}-by-length", f"{SHOWN[metric[0]][0]} by prompt length")]
    text += ["### LWIE's lead", "", "How much faster LWIE is than each engine, on the same model in both.", "",
             *figure("lead-by-length", "LWIE’s lead over each engine by prompt length"),
             "### Generation speed by kind of text", "", *figure("texts-generation", "Generation speed by kind of text"),
             "## Memory", "",
             "On Qwen3.5 the memory is the wired memory of the Mac above its level before the process. LWIE sets aside the memory of a context of 131,072 tokens for a prompt of any length, and oMLX's grows with the prompt. "
             "On Qwen4 the Splash study reads the peak of the process and the wired memory of the whole Mac, which are other quantities, so they are in the [tables](#qwen4-lwie-and-splash) alone.", ""]
    for metric in MEMORY:
        text += [*figure(f"{metric[0]}-by-length", metric[1])]
    text += ["## Qwen3.5 in numbers: LWIE, llama.cpp and oMLX", "",
             f"OmniCoder-9B in 8 bits. The percentage beside a rival is the change of LWIE against it. LWIE is {ours}. Each value of oMLX is the better one of its two memory limits.", "",
             *tables3(data, METRICS), *tables3(data, MEMORY),
             "## Qwen4: LWIE and Splash", "",
             "Qwen4-35B-A3B. The percentage beside Splash is the change of LWIE against it. The replies that repeat their request stand apart, as in the report of that study: "
             "an engine can guess such a reply from the request at almost no cost.", "", *tables4(data),
             "## Points where LWIE does not lead", "",
             f"Speed: {'none' if not lost else len(lost)} of {count} comparisons of this report, by the median." + ("" if not lost else " " + "; ".join(lost) + "."), "",
             "Memory is reported as measured. LWIE sets aside the memory of its whole context at the start, so it uses more than an engine whose memory grows with the prompt on short prompts. The tables above have every value.", "",
             "## Every chart of the three comparisons", "", *source_charts(data)]
    return "\n".join(numbered(text)).rstrip() + "\n"


def main():
    data = Data()
    chosen = draw(data, STUDY / "figures")
    (STUDY / "report.md").write_text(report(data, chosen), encoding="utf-8")
    print(chosen)


if __name__ == "__main__":
    sys.exit(main())

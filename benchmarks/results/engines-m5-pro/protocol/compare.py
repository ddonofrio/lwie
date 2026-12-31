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
SOURCES = {"llama": "omnicoder-m5-pro-v6", "omlx": "omnicoder-omlx-m5-pro", "splash": "qwen4-beside-splash-v2"}
# The study whose LWIE stands in the charts of memory of Qwen3.5.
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

    def study(self, rival):
        """The study that measured LWIE beside this engine. Each one times its own request, so LWIE's value belongs beside that rival alone."""
        return self.llama if rival == LLAMA else self.omlx

    def value(self, engine, case, setting, metric, beside=None):
        """One engine at one case of Qwen3.5. `beside` names the rival whose study gives LWIE's value."""
        _, _, column, scale, _, higher, _ = metric
        if engine == OMLX:
            return self.omlx.better(case, setting, column, scale, higher)
        study = (self.study(beside) if beside else self.ours) if engine == LWIE else self.llama
        return study.stat(case, ARMS[engine][setting == DRAFTS], column, scale)

    def cases(self, rival=None):
        if rival:
            return self.study(rival).cases()
        return [c for c in self.ours.cases() if c in self.llama.cases() or c in self.omlx.cases()]

    def lengths(self):
        return [c for c in self.cases() if c not in KINDS]

    def leads(self, metric, setting):
        """LWIE's change against each rival at each case of Qwen3.5, in percent."""
        out = {}
        for rival in (LLAMA, OMLX):
            for case in self.cases(rival):
                ours = self.value(LWIE, case, setting, metric, rival)
                theirs = self.value(rival, case, setting, metric)
                if ours and theirs:
                    out[case, rival] = change(ours[0], theirs[0])
        return out

    def leads4(self, measure, groups=None):
        """The same against Splash, at each prompt of each group."""
        return {(group, prompt): change(pair[LWIE4][0], pair[SPLASH][0]) for (m, group), points in self.splash.items()
                if m == measure and (groups is None or group in groups) for prompt, pair in points.items()}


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
    name = f"engines-{name}"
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




def series(data, metric, setting=DRAFTS):
    """The lines of a chart by length: engine, then (thousands of tokens, middle, lowest, highest).

    A chart of speed has each engine once, with its drafts on: llama.cpp and oMLX on OmniCoder-9B, Splash and LWIE on Qwen4.
    A chart of memory has the three engines of OmniCoder-9B, because the Splash study reads another quantity."""
    lines = {}
    for engine in (LLAMA, OMLX) if metric[6] else (LLAMA, OMLX, LWIE):
        points = [(int(c.split("-")[2]) // 1000, data.value(engine, c, setting, metric)) for c in data.lengths()]
        lines[engine] = [(x, *(shown(metric, v, x * 1000) if metric[6] else v)) for x, v in points if v]
    if metric[6]:
        long = data.splash.get((metric[6], "length-long"), {})
        for engine in (SPLASH, LWIE4):
            lines[engine] = [(THOUSANDS[p], *shown(metric, pair[engine], NOMINAL[p])) for p, pair in long.items()]
    return {k: v for k, v in lines.items() if v}


MODELS = {LLAMA: "OmniCoder-9B", OMLX: "OmniCoder-9B", LWIE: "OmniCoder-9B", SPLASH: "Qwen4-35B-A3B", LWIE4: "Qwen4-35B-A3B"}
SAID = "llama.cpp and oMLX ran OmniCoder-9B in 8 bits. Splash and LWIE ran Qwen4-35B-A3B. Every engine with its drafts on."


def named(engine):
    return f"{engine.split(',')[0]} ({MODELS[engine]})"


def by_length(data, metric, out, title=None):
    key, words, _, _, unit, higher, _ = metric
    if metric[6]:
        words, unit = SHOWN[key]
    note = f"Higher is better · {SAID}" if metric[6] else "OmniCoder-9B in 8 bits, with MTP · Mac mini, M5 Pro, 24 GiB · lower is better · the axis does not start at zero"
    fig, axs = frame(title or f"{words} by prompt length", note, 1, ["Mac mini, M5 Pro, 24 GiB · replies of 1,024 tokens" if metric[6] else ""], width=10.5)
    ax, rows, ends, top = axs[0], [], [], 0
    for engine, points in series(data, metric).items():
        color, _, mark = LOOK[engine]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        ax.plot(xs, ys, "-", color=color, lw=2.6 if engine == LWIE4 else 2, marker=mark, ms=6.5, mec="white", mew=1, mfc=color, label=named(engine), zorder=3)
        ax.vlines(xs, [p[2] for p in points], [p[3] for p in points], color=color, lw=1.5, alpha=0.7)
        ends.append([ys[-1], xs[-1], number(ys[-1])])
        top = max(top, *(p[3] for p in points))
        rows += [[engine.split(",")[0], MODELS[engine], *p] for p in points]
    floor = int(min(r[3] for r in rows)) - 1 if unit == "GiB" else 0
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + (top - floor) * 0.05)
    for y, x, text in ends:
        ax.text(131.5, y, text, va="center", fontsize=9.5, color=INK)
    ax.set_ylim(floor, top + (top - floor) * 0.1)
    ax.set_xlim(0, 141)
    ax.set_xticks(range(10, 131, 10))
    ax.set_xlabel("Prompt tokens (K)", labelpad=8)
    ax.set_ylabel(unit if unit != "GiB" else "Wired memory above the level before the process (GiB)")
    legend(fig, ax)
    save(fig, out, f"{key}-by-length", ["engine", "model", "prompt_k", "value", "lowest", "highest"], rows)


def common(data):
    """The prompt length at which all four engines have a value: the case of OmniCoder-9B and the prompt of Qwen4."""
    long = data.splash["generation", "length-long"]
    return [(c, p) for c in data.lengths() for p in long if NOMINAL[p] == int(c.split("-")[2])][-1]


def four(data, metric):
    """The four engines at the common length, as a chart shows them: llama.cpp, oMLX, Splash and LWIE."""
    case, prompt = common(data)
    tokens = NOMINAL[prompt]
    pair = data.splash[metric[6], "length-long"][prompt]
    return [(LLAMA, shown(metric, data.value(LLAMA, case, DRAFTS, metric), tokens)), (OMLX, shown(metric, data.value(OMLX, case, DRAFTS, metric), tokens)),
            (SPLASH, shown(metric, pair[SPLASH], tokens)), (LWIE4, shown(metric, pair[LWIE4], tokens))]


def headline(data, metric, out):
    """The four engines in one chart, at the prompt length that all four have."""
    key = metric[0]
    words, unit = SHOWN[key]
    bars = four(data, metric)
    tokens = NOMINAL[common(data)[1]]
    fig, axs = frame(f"{words}: LWIE beside llama.cpp, oMLX and Splash", f"Prompt of {tokens:,} tokens · Mac mini, M5 Pro, 24 GiB · every engine with its drafts on · higher is better", 1, [""], width=10.5)
    ax, ours, top = axs[0], bars[-1][1][0], max(b[1][2] for b in bars)
    for i, (engine, (middle, low, high)) in enumerate(bars):
        mine = engine == LWIE4
        ax.bar(i, middle, width=0.62, color=LOOK[engine][0], zorder=2)
        ax.vlines(i, low, high, color=INK, lw=1.2, zorder=3)
        ax.text(i, high + top * 0.02, number(middle), ha="center", va="bottom", fontsize=14 if mine else 11.5, color=INK, weight="bold" if mine else "normal")
        if mine:
            gains = "\n".join(f"{change(ours, v[0]):+.0f}% faster than {e}" for e, v in bars[:-1])
            ax.text(i, high + top * 0.1, gains, ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(len(bars)), [f"{e.split(',')[0]}\n{MODELS[e]}" for e, _ in bars], fontsize=11.5)
    for tick, (engine, _) in zip(ax.get_xticklabels(), bars):
        tick.set_color(INK)
        tick.set_weight("bold" if engine == LWIE4 else "normal")
    ax.set_xlim(-0.6, len(bars) - 0.4)
    ax.set_ylim(0, top * 1.38)
    ax.set_ylabel(unit)
    fig.subplots_adjust(bottom=0.2)
    fig.text(0.03, 0.035, "llama.cpp and oMLX ran OmniCoder-9B in 8 bits. Splash and LWIE ran Qwen4-35B-A3B.", fontsize=9.5, color=SOFT)
    save(fig, out, f"lead-{key}", ["engine", "model", "prompt_tokens", "value", "lowest", "highest"], [[e.split(",")[0], MODELS[e], tokens, *v] for e, v in bars])


def lead(data, out):
    """How much faster LWIE is than each engine at the common length, for each speed."""
    tokens = NOMINAL[common(data)[1]]
    fig, axs = frame("How much faster LWIE (Qwen4-35B-A3B) is than each engine", "Each bar is one of the other three engines, and its height is how much faster LWIE is than that engine.", 1, [f"Prompt of {tokens:,} tokens · Mac mini, M5 Pro, 24 GiB · higher is better"], width=10.5)
    ax, rows, top = axs[0], [], 0
    for k, metric in enumerate(METRICS):
        bars = four(data, metric)
        ours = bars[-1][1][0]
        for i, (engine, value) in enumerate(bars[:-1]):
            gained = change(ours, value[0])
            x = k + (i - 1) * 0.27
            ax.bar(x, gained, width=0.25, color=LOOK[engine][0], label=named(engine) if not k else None, zorder=2)
            ax.text(x, gained, f"{gained:+.0f}%", ha="center", va="bottom", fontsize=10.5, color=INK)
            top = max(top, gained)
            rows.append([metric[0], engine, MODELS[engine], tokens, gained])
    ax.set_xticks(range(len(METRICS)), [SHOWN[m[0]][0] for m in METRICS], fontsize=11.5)
    ax.set_ylim(0, top * 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    ax.set_ylabel("LWIE is faster than this engine by")
    legend(fig, ax)
    save(fig, out, "lead-by-length", ["measure", "engine", "model", "prompt_tokens", "lwie_faster_percent"], rows)


def texts(data, out):
    """Generation by kind of text: prompts of 10K on OmniCoder-9B, short prompts on Qwen4."""
    metric = METRICS[0]
    fig, axs = frame("Generation speed by kind of text", f"Tokens per second, higher is better · {SAID}", 1,
                     ["Temperature 0 · prompts of 10K tokens in llama.cpp and oMLX, short prompts in Splash and LWIE"], width=10.5)
    ax, rows, top = axs[0], [], 0
    short = data.splash["generation", "short-greedy"]
    kinds = [("code", "sweep-code-10000-x1"), ("prose", "text-prose-10000-x1")]
    engines = (LLAMA, OMLX, SPLASH, LWIE4)
    for i, engine in enumerate(engines):
        values = [short[kind][engine] if engine in (SPLASH, LWIE4) else data.value(engine, case, DRAFTS, metric) for kind, case in kinds]
        xs = [k + (i - 1.5) * 0.2 for k in range(len(kinds))]
        bars = ax.bar(xs, [v[0] for v in values], width=0.19, color=LOOK[engine][0], label=named(engine), zorder=2)
        ax.bar_label(bars, [number(v[0]) for v in values], padding=5, fontsize=10, color=INK)
        ax.vlines(xs, [v[1] for v in values], [v[2] for v in values], color=INK, lw=1.2, zorder=3)
        top = max(top, *(v[2] for v in values))
        rows += [[engine.split(",")[0], MODELS[engine], kind, *v] for (kind, _), v in zip(kinds, values)]
    ax.set_xticks(range(len(kinds)), [k for k, _ in kinds], fontsize=11.5)
    ax.set_ylim(0, top * 1.12)
    ax.set_ylabel("Tokens per second")
    legend(fig, ax)
    save(fig, out, "texts-generation", ["engine", "model", "text", "value", "lowest", "highest"], rows)


def draw(data, out):
    for metric in METRICS:
        headline(data, metric, out)
        by_length(data, metric, out)
    lead(data, out)
    for metric in MEMORY:
        by_length(data, metric, out, title=metric[1] + ", OmniCoder-9B")
    texts(data, out)
    return common(data)


def cell(stat, ours=None):
    if not stat:
        return ""
    return number(stat[0]) + (f" ({change(ours[0], stat[0]):+.1f}%)" if ours else "")


def tables3(data, metrics, rival):
    """One table for each measure and setting: LWIE and one rival of Qwen3.5, both from the study of that rival, with LWIE's change in parentheses."""
    out = []
    drafts = {LLAMA: "MTP, 4 drafts", OMLX: "adaptive MTP", LWIE: "adaptive MTP"}
    for metric in metrics:
        for setting in (PLAIN, DRAFTS):
            rows = []
            for case in data.cases(rival):
                ours, theirs = data.value(LWIE, case, setting, metric, rival), data.value(rival, case, setting, metric)
                if ours and theirs:
                    rows.append(f"| {label_of(case)} | {cell(ours)} | {cell(theirs, ours)} |")
            if rows:
                head = [f"{e} · {drafts[e]}" if setting == DRAFTS else e for e in (LWIE, rival)]
                out += [f"**{metric[1]} ({metric[4]}). {setting}**", "", f"| Prompt | {head[0]} | {head[1]} |", "| --- | ---: | ---: |", *rows, ""]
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
    return [f"![{words}](figures/engines-{name}.png)", "", f"[CSV](figures/engines-{name}.csv) · [SVG](figures/engines-{name}.svg)", ""]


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
        "The charts of the four engines show each engine once, with its drafts on and with the model named beside it: llama.cpp and oMLX with OmniCoder-9B, and Splash and LWIE with Qwen4-35B-A3B. "
        "So in those charts LWIE and Splash share a model, and the distance from LWIE to llama.cpp and oMLX joins the engine and the model. "
        "The [tables](#qwen35-in-numbers-lwie-llamacpp-and-omlx) and the [charts of each comparison](#every-chart-of-the-three-comparisons) have LWIE beside llama.cpp and oMLX on OmniCoder-9B itself.", "",
        "| Engine | Version | Model and weights | Drafts | Source of its values |", "| --- | --- | --- | --- | --- |",
        f"| LWIE on Qwen3.5 | {ours} | OmniCoder-9B, GGUF Q8_0 | Adaptive MTP, its default | Beside each engine, the comparison with that engine: [llama.cpp](../{data.sources['llama']}/report.md), {data.llama.summary['rounds']['lwie']} rounds, and [oMLX](../{data.sources['omlx']}/report.md), {rounds['lwie'][0] if isinstance(rounds['lwie'], list) else rounds['lwie']} rounds |",
        f"| llama.cpp | `7b923e60` | OmniCoder-9B, GGUF Q8_0 | MTP with 4 drafts | [Comparison with llama.cpp](../{data.sources['llama']}/report.md), {data.llama.summary['rounds']['llama']} rounds |",
        f"| oMLX | {data.omlx.summary['omlx']} | OmniCoder-9B, MLX 8 bits | Its own adaptive MTP | [Comparison with oMLX](../{data.sources['omlx']}/report.md), {rounds['omlx'][0]} to {rounds['omlx'][1]} rounds |",
        f"| Splash | 1.9.1 | Qwen4-35B-A3B, UD-IQ4_XS | The draft of its own launch | [Comparison with Splash](../{data.sources['splash']}/report.md), 8 replies in 4 processes |",
        f"| LWIE on Qwen4 | 0.59.3-beta | Qwen4-35B-A3B, UD-IQ4_XS | DFlash2 | The same. [Its values stand for {ours}](../{data.sources['splash']}/report.md) |", "",
        "MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. Every reply has 1,024 tokens, and each engine answers one request at a time. "
        "The fan is at its maximum for every engine. Each value is the median of its rounds or replies, and its line joins the lowest and the highest.", "",
    ]
    if ours != old:
        raise SystemExit(f"LWIE on Qwen3.5 is {old} beside llama.cpp and {ours} beside oMLX: the report states one version")
    text += ["LWIE on Qwen3.5 was measured twice at this version, beside llama.cpp and beside oMLX. The two comparisons time different requests: beside llama.cpp the first request of a new process, for both engines, "
             "and beside oMLX the request after a short one. So the tables have LWIE's values of each comparison beside the engine of that comparison alone. "
             "The [method](method.md#two-values-of-lwie-on-qwen35) states it.", ""]
    text += ["## The four engines at one prompt length", "",
             f"A prompt of {NOMINAL[chosen[1]]:,} tokens, the length at which all four engines have a value. "
             "Higher is better in every chart of speed: the charts show the time to the first token as the prompt tokens read in a second, and the time of the whole request as the requests finished in an hour. The tables have the times in seconds.", ""]
    for metric in METRICS:
        text += [f"### {SHOWN[metric[0]][0]}", "", *figure(f"lead-{metric[0]}", f"{SHOWN[metric[0]][0]}: LWIE beside llama.cpp, oMLX and Splash")]
    text += ["## The four engines by prompt length", "",
             "Coding prompts of 10K to 125K tokens in llama.cpp and oMLX, and new texts of 4,000, 32,000, 100,000 and 129,000 tokens in Splash and LWIE.", ""]
    for metric in METRICS:
        text += [f"### {SHOWN[metric[0]][0]}", "", *figure(f"{metric[0]}-by-length", f"{SHOWN[metric[0]][0]} by prompt length")]
    text += ["### How much faster LWIE is", "", f"At the prompt of {NOMINAL[chosen[1]]:,} tokens.", "",
             *figure("lead-by-length", "How much faster LWIE is than each engine"),
             "### Generation speed by kind of text", "", *figure("texts-generation", "Generation speed by kind of text"),
             "## Memory", "",
             "The three engines that ran OmniCoder-9B, LWIE among them, with MTP. The memory is the wired memory of the Mac above its level before the process. LWIE sets aside the memory of a context of 131,072 tokens for a prompt of any length, and oMLX's grows with the prompt. LWIE's line is the one of its comparison with oMLX, and the tables have its memory in each comparison. "
             "On Qwen4 the Splash study reads the peak of the process and the wired memory of the whole Mac, which are other quantities, so they are in the [tables](#qwen4-lwie-and-splash) alone.", ""]
    for metric in MEMORY:
        text += [*figure(f"{metric[0]}-by-length", metric[1])]
    text += ["## Qwen3.5 in numbers: LWIE, llama.cpp and oMLX", "",
             f"OmniCoder-9B in 8 bits. The percentage beside a rival is the change of LWIE against it. LWIE is {ours} in both comparisons.", "",
             "### LWIE and llama.cpp", "",
             "Both engines answer the timed request as the first one of a new process, so the time to the first token and the whole request hold what a first request costs each engine.", "",
             *tables3(data, METRICS, LLAMA), *tables3(data, MEMORY, LLAMA),
             "### LWIE and oMLX", "",
             "Both engines answer a short request before the timed one. Each value of oMLX is the better one of its two memory limits.", "",
             *tables3(data, METRICS, OMLX), *tables3(data, MEMORY, OMLX),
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

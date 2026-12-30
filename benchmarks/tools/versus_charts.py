"""The charts of a comparison of LWIE and Splash, and the short report that holds them.

A chart is drawn only if each of its points was measured in every engine of it, in the
same number of visits and in at least two mirrored rounds. Otherwise its gaps are named.
"""
import csv
import re
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools import versus_report as tables

plt.rcParams.update({"svg.hashsalt": "lwie-v1", "svg.fonttype": "none", "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

SPLASH, LWIE, ALL = "splash", "lwie", "splash-all"
NAMES = {SPLASH: "Splash 1.9.1", ALL: "Splash 1.9.1, all rows verified", LWIE: "LWIE"}
COLORS = {SPLASH: "#006a96", ALL: "#7fb4ca", LWIE: "#b74b09"}
INK, SOFT, GRID = "#182738", "#344d63", "#dce4ec"
ROUNDS = 2  # The fewest mirrored rounds of a point

# What each short prompt asks for
SHORT = {"code": "Python function", "code-new": "Go function", "prose": "Short story", "prose-new": "Explanation"}
BRIEF = {"code-64": 64, "code-256": 256, "code-1k": 1024}
LONG = {"code-4k": 4000, "code-32k": 32000, "code-100k": 100000, "code-129k": 129000}
EDITS = {"edit": "Code file", "edit-long": "Longer code file", "edit-prose": "Prose"}
# Splash's launch sets the first, and LWIE draws in the same way
SAMPLED, GREEDY = "temperature 1.0, top-p 0.95, top-k 20", "temperature 0"

# The figure of a visit, its section, the words of its axis, its digits, and whether more (1) or less (-1) is better
MEASURES = {
    "generation": ("tok_s", "Generation", "Generation (tokens/s)", 1, 1),
    "first-token": ("ttft_s", "First token", "First token (s)", 2, -1),
    "request": ("request_s", "Whole request", "Whole request (s)", 2, -1),
    "memory": ("peak_footprint_gb", "Memory", "Peak footprint of the process (GB)", 2, -1),
    "wired": ("wired_peak_gb", "Memory", "Peak wired memory above the idle Mac (GB)", 2, -1),
}
TITLES = {"memory": "Memory of the process", "wired": "Wired memory"}
# The title on the image, where it says more than the section
HEADINGS = TITLES | {"first-token": "Time to first token (lower is better)", "request": "Whole request, 1,024 tokens (lower is better)"}
# A text that is written again ends where the given one ends, at 431 to 1,024 tokens
HEADINGS_OF_EDITS = HEADINGS | {"request": "Whole request (lower is better)"}
# The requests of a chart: its stage, its series, its prompts, what they are and how they are sampled
GROUPS = {
    "short-sampled": ("main", "L", SHORT, "Short prompts", SAMPLED),
    "short-greedy": ("main", "G", SHORT, "Short prompts", GREEDY),
    "length-short": ("depth", "D", BRIEF, "Prompts of 64 to 1,024 tokens", GREEDY),
    "length-long": ("depth", "D", LONG, "Prompts of 4,000 to 129,000 tokens", GREEDY),
    "edit-sampled": ("repeat", "E", EDITS, "Rewriting a given text with a small change", SAMPLED),
    "edit-greedy": ("repeat", "EG", EDITS, "Rewriting a given text with a small change", GREEDY),
    "second-turn": ("depth", "T", {"code-4k": 4000, "code-32k": 32000}, "Second turn of a conversation", GREEDY),
}


MEMORY = ("short-sampled", "length-long")  # The groups whose memory is drawn. The other lengths hold no more than the first


def value(row, field):
    if field.endswith("_gb"):
        found = row.get(field.removesuffix("_gb") + "_bytes")
        return None if found is None else found / 1e9
    return row[field]


def drawn(measure, group, plan):
    """Whether a plan has this chart. A second turn is about its first token alone."""
    stage, series, *_ = GROUPS[group]
    if stage not in plan["stages"] or MEASURES[measure][1] == "Memory" and group not in MEMORY:
        return False
    return series != "T" or measure == "first-token" and any(cell.startswith("T:") for cell in plan["stages"][stage]["cells"])


def arms(group, plan):
    """The engines of a chart, LWIE last."""
    stage = GROUPS[group][0]
    return (SPLASH, ALL, LWIE) if stage == "repeat" and ALL in plan["stages"][stage]["processes"] else (SPLASH, LWIE)


def points(rows, measure, group, shown=(SPLASH, LWIE)):
    """`{prompt: {arm: figures}}` of a chart, and what is missing in it."""
    field = MEASURES[measure][0]
    stage, series, prompts = GROUPS[group][:3]
    found, gaps = {}, []
    for prompt in prompts:
        sides = {}
        for arm in shown:
            own, computed = {}, 0
            for row in rows:
                # The visits that a block added to `main` are of the same request in the same place, so they count
                if (tables.length_of(row), row["series"], row["prompt"], tables.arm_of(row["process"])) == (stage, series, prompt, arm) and value(row, field) is not None:
                    own.setdefault(row["process"], []).append(value(row, field))
                    computed += field == "request_s" and bool(row.get("computed"))
            middle = [statistics.median(values) for values in own.values()]
            sides[arm] = {"median": statistics.median(one for values in own.values() for one in values) if own else None,
                          "low": min(middle, default=None), "high": max(middle, default=None), "processes": len(own), "visits": sum(map(len, own.values())), "computed": computed,
                          "replies": [one for values in own.values() for one in values]}
            if len(own) < ROUNDS:
                gaps.append(f"{prompt}: {len(own)} rounds of {NAMES[arm]}")
        if len({(one["processes"], one["visits"]) for one in sides.values()}) > 1:
            gaps.append(f"{prompt}: " + ", ".join(f"{NAMES[arm]} has {one['visits']} visits in {one['processes']} processes" for arm, one in sides.items()))
        found[prompt] = sides
    return found, gaps


def standing(sides, arm, measure):
    """Where LWIE stands against an arm of Splash. Two engines whose processes overlap in their medians are level."""
    ours, theirs = sides[LWIE], sides[arm]
    if ours["low"] <= theirs["high"] and theirs["low"] <= ours["high"]:
        return "level"
    return "LWIE ahead" if MEASURES[measure][4] * (ours["median"] - theirs["median"]) > 0 else "Splash ahead"


def worse(sides, arm, measure):
    """Whether LWIE's median is the worse one, also at a level point."""
    return MEASURES[measure][4] * (sides[LWIE]["median"] - sides[arm]["median"]) < 0


def number_of(counts):
    return f"{min(counts)}" if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"


def slow_replies(chart, prompts, digits):
    """Names each reply that took more than twice the median of its bar."""
    text = []
    for prompt, sides in chart.items():
        for arm, side in sides.items():
            slow = sorted(one for one in side["replies"] if one > 2 * side["median"])
            if slow:
                rest = [one for one in side["replies"] if one not in slow]
                text.append(f"{NAMES[arm]} at {prompts[prompt]:,} tokens: {len(slow)} of {side['visits']} replies took {' and '.join(f'{one:.{digits}f}' for one in slow)} s, the others {min(rest):.{digits}f} to {max(rest):.{digits}f} s.")
    return " ".join(text)


def draw(file, chart, measure, group, version=None):
    _, title, axis, digits, _ = MEASURES[measure]
    _, _, prompts, subject, sampling = GROUPS[group]
    order, shown = list(prompts), list(next(iter(chart.values())))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    each = GROUPS[group][1] == "T"  # A slow second turn is one reply among fast ones, and the median of its process hides that
    slow = slow_replies(chart, prompts, digits) if each else ""
    fig.subplots_adjust(left=0.1, right=0.965, top=0.725 if slow else 0.77, bottom=0.2)
    heading = f"{(HEADINGS_OF_EDITS if prompts is EDITS else HEADINGS).get(measure, title)} · {subject}"
    fig.text(0.055, 0.923, heading, weight="bold", fontsize=17 if len(heading) < 60 else 14, color=INK)
    sides = [side for one in chart.values() for side in one.values()]
    fig.text(0.055, 0.86, f"Qwen4-35B-A3B · UD-IQ4_XS  /  Mac mini · M5 Pro · 24 GB  /  one request at a time  /  {sampling}", fontsize=10, color=SOFT)
    fig.text(0.055, 0.815, f"Median of {number_of([side['visits'] for side in sides])} replies in {number_of([side['processes'] for side in sides])} processes of each engine. {'Each point is one reply.' if each else 'The thin line spans the medians of the processes.'}", fontsize=10, color=SOFT)
    fig.text(0.055, 0.77, slow, fontsize=10, color=SOFT)
    if any(side["computed"] for side in sides):
        fig.text(0.055, 0.115, "* Some of these replies ended before 1,024 tokens. Their time is computed for 1,024: first token, then the measured rate.", fontsize=9, color=SOFT)
    top = max(max(side["replies"]) if each else side["high"] for side in sides)
    width = 0.8 / len(shown)
    for place, arm in enumerate(shown):
        at = [index + (place - (len(shown) - 1) / 2) * width for index in range(len(order))]
        own = [chart[prompt][arm] for prompt in order]
        ax.bar(at, [one["median"] for one in own], width * 0.94, color=COLORS[arm], label=NAMES[arm] + (f" {version}" if version and arm == LWIE else ""))
        # The number stands on its bar, at the height that it names. The spread is drawn to the right of it.
        for x, one in zip(at, own, strict=True):
            if each:
                step = width * 0.42 / len(one["replies"])
                ax.scatter([x + step * (index + 0.5) for index in range(len(one["replies"]))], one["replies"], s=26, color=INK, edgecolors="white", linewidths=0.8, zorder=3)
            else:
                ax.vlines(x + width * 0.34, one["low"], one["high"], colors=INK, lw=1.2)
            ax.annotate(f"{one['median']:.{digits}f}{'*' if one['computed'] else ''}", (x - width * (0.24 if each else 0.08), one["median"]), (0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_xticks(range(len(order)), [f"{prompts[prompt]:,} tokens" if isinstance(prompts[prompt], int) else prompts[prompt] for prompt in order])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylim(0, top * 1.13)
    ax.set_ylabel(axis)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)
    fig.legend(loc="lower center", ncol=len(shown), frameon=False, bbox_to_anchor=(0.5, 0.015))
    for kind in ("svg", "png"):
        fig.savefig(file.with_suffix("." + kind), dpi=155, facecolor="white", metadata={"Date": None} if kind == "svg" else {})
    plt.close(fig)
    with file.with_suffix(".csv").open("w", newline="", encoding="utf-8") as out:
        lines = csv.writer(out, lineterminator="\n")
        lines.writerow(["prompt", "engine", "median", "lowest_process", "highest_process", "processes", "visits", "computed"])
        for prompt, one in chart.items():
            lines.writerows([prompt, NAMES[arm], *(f"{side[name]:.4f}" for name in ("median", "low", "high")), side["processes"], side["visits"], side["computed"]] for arm, side in one.items())


def side_by_side(charts, only=None):
    """Every point of every chart as a line of a table, or those of one standing."""
    body = []
    for (measure, group), chart in charts.items():
        _, title, axis, digits, _ = MEASURES[measure]
        unit = re.search(r"\((.+)\)$", axis)[1]
        for prompt, sides in chart.items():
            for arm in list(sides)[:-1]:
                stands = standing(sides, arm, measure)
                if only not in (None, stands):
                    continue
                theirs, ours = sides[arm], sides[LWIE]
                shown = [f"{one['median']:.{digits}f}{'*' if one['computed'] else ''} ({one['low']:.{digits}f} to {one['high']:.{digits}f})" for one in (theirs, ours)]
                change = f"{ours['median'] - theirs['median']:+.2f} GB" if unit == "GB" else f"{ours['median'] / theirs['median'] - 1:+.1%}"  # The allowance of memory is 1 GB and not a share
                body.append([f"{TITLES.get(measure, title)}, {unit}", f"`{prompt}`{', second turn' if GROUPS[group][1] == 'T' else ''}, {GROUPS[group][4]}", "all rows verified" if arm == ALL else "as launched", *shown, change, stands, ours["processes"], ours["visits"]])
    return tables.table(["Figure", "Request", "Splash", "Splash 1.9.1", "LWIE", "LWIE against Splash", "Standing", "Processes", "Replies"], body, right=(3, 4, 5, 7, 8)) if body else []


def kinds_of_text(rows):
    """The rate after the long prompts, with every reply and with those that are new text. Both readings are of the same replies."""
    body = []
    for words, own in (("every reply", rows), ("new text", [row for row in rows if (row.get("repeated") or 0) < tables.NEW_TEXT])):
        for prompt, sides in points(own, "generation", "length-long")[0].items():
            shown = [f"{one['median']:.1f} ({one['low']:.1f} to {one['high']:.1f}), {one['visits']}" if one["visits"] else "none" for one in sides.values()]
            stands = standing(sides, SPLASH, "generation") if all(one["processes"] >= ROUNDS for one in sides.values()) else "too few replies"
            body.append([f"{LONG[prompt]:,}", words, *shown, stands])
    body.sort(key=lambda line: int(line[0].replace(",", "")))
    return tables.table(["Tokens of the prompt", "Replies counted", "Splash 1.9.1, tokens/s", "LWIE, tokens/s", "Standing"], body, right=(0,))


def swap(processes):
    """The swap in use around every process, in the order of the run."""
    shown = lambda size: "–" if size is None else f"{size / (1 << 20):,.0f}"  # noqa: E731
    return tables.table(["Process", "Engine", "Before, MiB", "Highest, MiB", "After, MiB"],
                        [[row["process"], tables.NAMES[row["engine"]], *(shown(row.get(f"swap_{name}_bytes")) for name in ("before", "highest", "after"))] for row in processes if row.get("finished")], right=(2, 3, 4))


def make(found, title, folder, about=None, version=None):
    """Draws the charts and writes `report.md`. Returns the gaps and the points where LWIE's median is worse."""
    images = folder / "charts"
    images.mkdir(parents=True, exist_ok=True)
    for old in images.iterdir():
        if old.suffix in (".svg", ".png", ".csv"):
            old.unlink()
    charts, gaps, lost = {}, [], []
    for measure in MEASURES:
        for group in GROUPS:
            if not drawn(measure, group, found["plan"]):
                continue
            chart, missing = points(found["counted"], measure, group, arms(group, found["plan"]))
            if missing:
                gaps += [f"{measure}-{group}: {one}" for one in missing]
                continue
            charts[measure, group] = chart
            lost += [f"{measure}-{group}: {prompt}, LWIE {sides[LWIE]['median']:.3f} against {sides[arm]['median']:.3f} of {NAMES[arm]}, {standing(sides, arm, measure)}"
                     for prompt, sides in chart.items() for arm in list(sides)[:-1] if worse(sides, arm, measure)]
            draw(images / f"{measure}-{group}", chart, measure, group, version)
    text = [f"# {title}", "", "[Method](../../qwen4-comparison.md) · [All tables](README.md) · [Every reply](visits.tsv)", "", *([about, ""] if about else [])]
    for section in dict.fromkeys(one[1] for one in MEASURES.values()):
        own = [key for key in charts if MEASURES[key[0]][1] == section]
        if own:
            text += [f"## {section}", ""]
            if section == "Whole request" and found["plan"].get("defaults"):
                text += [tables.equal_length(found["plan"]["tokens"]) + " An asterisk marks a point with such replies.", ""]
        for measure, group in own:
            name = f"{measure}-{group}"
            words = f"{GROUPS[group][3]}, {GROUPS[group][4]}" + (", wired memory of the Mac" if measure == "wired" else ", memory of the process" if measure == "memory" else "")
            text += [f"**{words}** · [CSV](charts/{name}.csv) · [SVG](charts/{name}.svg)", "", f"![{section}. {words}](charts/{name}.png)", ""]
            if group == "second-turn" and found.get("turns"):
                text += [found["turns"], ""]
    if any((group == "length-long") for _, group in charts):
        text += ["## New and repeated text after long prompts", "", f"At temperature 0 a reply can repeat itself or its prompt, and a draft guesses such text almost whole. A reply is new text if under half of its runs of {tables.RUN} words came before. This rule was fixed before the series. It sorts each engine's replies by their own text, so the two columns need not hold the same prompts. A cell has the median, the lowest and the highest median of a process, and the replies.", "", *kinds_of_text(found["counted"]), ""]
    if work := tables.work_part(found):
        text += ["## Cycles, experts and slots", "", *work, ""]
    if found["fidelity"]:
        text += ["## Fidelity", "", *tables.fidelity_part(found["fidelity"], found["work"]), ""]
    if gaps:
        text += ["## Charts that are missing", "", *(f"- {one}." for one in gaps), ""]
    if behind := side_by_side(charts, "Splash ahead"):
        text += ["## Where Splash is ahead", "", *behind, ""]
    if charts:
        text += ["## Side by side", "", "The median of the replies, and in parentheses the lowest and the highest median of a process. Level: these ranges overlap. The 95% intervals in [all tables](README.md) are the stricter reading, so a point can be level here and have a difference there.", "", *side_by_side(charts), ""]
    text += ["## Swap", "", *swap(found["processes"]), ""]
    (folder / "report.md").write_text("\n".join(text), encoding="utf-8")
    return gaps, lost

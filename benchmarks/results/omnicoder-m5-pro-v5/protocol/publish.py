"""Package the evidence, rebuild it offline and write the report and the README section."""

import argparse
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from cases import DEFAULT, FOUND, LONG, LWIE, LWIE_MTP, STOCK, STOCK_MTP
from archive import pack, unpack
from battery import STOCK_REV, inputs
from charts import BARS, LINES, SINGLES, single_title
from release import checksums, compare
from results import ACCEPTED, BETTER, Index, generate, name_of
from tools.metrics import require
from tools.validate import read, write

ISSUE = "https://github.com/ddonofrio/lwie/issues/283"
WHERE = "benchmarks/results/omnicoder-m5-pro-v5"
SECTION = ("### Qwen3.5 (OmniCoder-9B) — LWIE vs. llama.cpp", "Every other speed figure")
VISIT_NAMES = dict(first="First request", second="Second request, without a pause")
METRICS = dict(total_ns=("Request time", "s", 1e9), ttft_ns=("First token", "s", 1e9), prefill_tps=("Prefill", "tokens/s", 1),
               generation_tps=("Generation", "tokens/s", 1), prompt_peak=("Memory in the prompt, peak", "GiB", 2**30),
               reply_held=("Memory in the reply, held", "GiB", 2**30), reply_peak=("Memory in the reply, peak", "GiB", 2**30))
SPEED = ("total_ns", "prefill_tps", "generation_tps")
MEMORY = ("prompt_peak", "reply_held", "reply_peak")
# The measured commit went into main with an equal tree, under this name.
IN_MAIN = {"a06dd3ecc85647f79e7cf04eb647d4d9f9c8a6b4": "4ca53c7dc41a200b47c72791f9947141989edd6e"}
TITLES = {spec[0]: spec[1] for spec in (*LINES, *BARS)}
TITLES |= {name: single_title(whole, panel) for name, whole, panel in SINGLES}
# Evidence -------------------------------------------------------------------

# What other programs did on the Mac before a process. Their names stay on the Mac.
PRIVATE = ("busiest", "disturbing", "engines")


def members_of(work):
    return [work / "builds.json", *(p for part in ("runs", "conditions/runs") for p in sorted((work / part).rglob("*")) if p.is_file())]


def staged(work, folder):
    """A copy of the evidence without the names of the programs that ran beside the study."""
    out = []
    for path in members_of(work):
        target = folder / path.relative_to(work)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.name.endswith(".before.json"):
            write(target, {k: v for k, v in read(path).items() if k not in PRIVATE})
        else:
            shutil.copyfile(path, target)
        out.append(target)
    return out


def package(work, release):
    require(not release.exists(), "A fresh release folder")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        pack(folder, release / "evidence", staged(work, folder))
    rebuild(release, release / "results")
    (release / "SHA256SUMS").write_text(checksums(release))


def rebuild(release, destination):
    """The values from the published evidence, with the prompts and stock replies of the first study."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve() / "work"
        unpack(release / "evidence", work)
        inputs(work)
        generate(work, destination)


def reproduce(release, destination):
    require((release / "SHA256SUMS").read_text() == checksums(release), "Release checksums")
    rebuild(release, destination)
    compare(release / "results", destination)


# Text -----------------------------------------------------------------------

def number(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def table(header, rows, left=1):
    marks = ["---" if i < left else "---:" for i in range(len(header))]
    return ["| " + " | ".join(r) + " |" for r in (header, marks, *rows)] + [""]


def revision(summary):
    commit = IN_MAIN.get(summary["commit"], summary["commit"])
    return f"[LWIE {commit[:8]}](https://github.com/ddonofrio/lwie/commit/{commit})"


def size(name):
    case = FOUND[name]
    return f"{case.tokens // 1000}K" + (f" × {case.lanes}" if case.lanes > 1 else "") + ("" if case.kind == "code" else " " + case.kind)


def point(name):
    """The case with its capacity where the same prompt runs at two of them."""
    return size(name) + (", several-request driver" if name in ("pair-code-50000-x1", "scale-code-10000-x1") else "")


def called(arm, case):
    return name_of(arm, FOUND[case].single)


def shown(row, metric, digits=2):
    stat = row["stats"][metric]
    return number(stat["middle"] / METRICS[metric][2], digits)


def ranged(row, metric):
    stat, scale = row["stats"][metric], METRICS[metric][2]
    return f"{number(stat['middle'] / scale)} ({number(stat['low'] / scale)} to {number(stat['high'] / scale)})"


def figure(name, note=""):
    base = f"data/results/figures/{name}"
    return [f"## {TITLES[name]}", "", *([note, ""] if note else []), f"![{TITLES[name]}]({base}.png)", "", f"[CSV]({base}.csv) · [SVG]({base}.svg)", ""]


NOTES = {
    "generation": "The last point is a prompt of 125K, and the coding prompts accept nearly every draft.",
    "speedup": "The time of the whole request beside llama.cpp without MTP, which is 1. Twice the speed is 2.",
    "several-generation": "Several requests at once run in the [benchmark driver](method.md#several-requests-at-once). The LWIE service answers one request at a time.",
    "memory-prompt": "The wired memory of the Mac above its level before the process.",
    "acceptance": "At most four drafts per verification. Where the two replies part, both count up to there.",
}


def comparison(summary, verdicts, arm, rival, metrics, visit="first"):
    """One row for each case, with the values of both engines and the lead of LWIE."""
    index = Index(summary)
    lead = {(v["case"], v["arm"], v["visit"], v["metric"]): v for v in verdicts}
    rows = []
    for name in FOUND:
        own, other = (index.rows.get((name, a, visit)) for a in (arm, rival))
        if own and other:
            cells = [point(name)]
            for m in metrics:
                v = lead[name, arm, visit, m]
                cells += [shown(other, m), shown(own, m), f"{100 * (v['lwie'] / v['llama'] - 1):+.1f}%" + (" level" if v["result"] == "level" else "")]
            rows.append(cells)
    head = ["Input"] + [f"{who}{METRICS[m][0]} ({METRICS[m][1]})" if who else "Change" for m in metrics for who in ("llama.cpp · ", "LWIE · ", "")]
    return table(head, rows)


def report(root):
    data = root / "data/results"
    summary, verdicts = read(data / "summary.json"), read(data / "verdicts.json")
    index = Index(summary)
    dates = " to ".join(dict.fromkeys((summary["dates"][0], summary["dates"][-1])))
    lines = [f"# LWIE {summary['version']} beside llama.cpp: Qwen3.5", ""]
    if summary["synthetic"]:
        lines += ["**Rehearsal on synthetic values. No number here is a measurement.**", ""]
    lines += [f"OmniCoder-9B Q8_0 on a Mac mini with Apple M5 Pro and 24 GiB, {summary['system']}. Both engines ran side by side, two mirrored rounds, {summary['processes']} processes, {dates}. Every reply has 1,024 tokens. Each value is the midpoint of the two rounds, and its line joins both.", "",
              f"[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #283]({ISSUE}) · {revision(summary)} · [llama.cpp {STOCK_REV[:8]}](https://github.com/ggml-org/llama.cpp/commit/{STOCK_REV})", ""]
    lines += ["**The names in the charts.** MTP is multi-token prediction: an engine guesses the next tokens, called drafts, and checks them in one pass.", "",
              *table(["Name", "What runs"], [
                  ["llama.cpp, LWIE", "Each engine without MTP"],
                  ["llama.cpp · MTP, 4 drafts", "llama.cpp with four drafts in each pass"],
                  ["LWIE · MTP, 4 drafts", "LWIE held to the same four drafts, to compare the engines alone"],
                  ["LWIE · adaptive MTP", "LWIE chooses the number of drafts, from the prediction head and from repeated text. It is the default when an application loads LWIE with a prediction head, and the way the several-request driver runs"]], 2)]
    for spec in (*LINES, *BARS):
        lines += figure(spec[0], NOTES.get(spec[0], ""))

    lines += ["## One setting alone", "", "The four charts of the front page, with the values of the charts above.", ""]
    for name, _, _ in SINGLES:
        lines += [f"![{TITLES[name]}](data/results/figures/{name}.png)", "", f"[CSV](data/results/figures/{name}.csv) · [SVG](data/results/figures/{name}.svg)", ""]

    pairs = ((LWIE, STOCK, "MTP off"), (LWIE_MTP, STOCK_MTP, "MTP on. Four drafts in both engines, and adaptive MTP in LWIE where the several-request driver runs"), (DEFAULT, STOCK_MTP, "LWIE with adaptive MTP, as an application loads it, beside llama.cpp with MTP and four drafts"))
    lines += ["## Speed in numbers", "", "The first request of each process. `level` marks points where the ranges of the two engines meet.", ""]
    for arm, rival, title in pairs:
        lines += [f"**{title}**", "", *comparison(summary, verdicts, arm, rival, SPEED)]
    lines += ["## Memory in numbers", ""]
    for arm, rival, title in pairs:
        lines += [f"**{title}**", "", *comparison(summary, verdicts, arm, rival, MEMORY)]

    lines += ["## Points where LWIE does not lead", ""]
    rest = [v for v in verdicts if v["result"] != "ahead"]
    if rest and all(v["metric"] in MEMORY for v in rest):
        most = max(rest, key=lambda v: v["lwie"] - v["llama"])
        more = (most["lwie"] - most["llama"]) / 1e9
        limit = ("Every point is within that limit." if more <= 1 else "Every point is within that limit with the ordinary tolerance of a measurement." if more <= 1.01 else "Not every point is within that limit.")
        lines += [f"LWIE leads every comparison of speed. These are all of memory, where the project accepts up to 1 GB more than the other engine for the speed. {limit} The largest difference is {more:.3f} GB, at {point(most['case'])}, {called(most['arm'], most['case'])}.", ""]
    if rest:
        lines += table(["Input", "Arm", "Request", "Metric", "llama.cpp", "LWIE", "Result"],
                       [[point(v["case"]), called(v["arm"], v["case"]), VISIT_NAMES[v["visit"]], METRICS[v["metric"]][0],
                         *(f"{number(v[k] / METRICS[v['metric']][2])} {METRICS[v['metric']][1]}" for k in ("llama", "lwie")), v["result"]] for v in rest], 4)
    else:
        lines += [f"None of the {len(verdicts):,} [comparisons](data/results/verdicts.json).", ""]

    lines += ["## Second request", "", "Measured at 10K and 110K only.", ""]
    rows = [[size(r["case"]), called(r["arm"], r["case"]), *(cell for m in ("total_ns", "generation_tps") for cell in (shown(index.rows[r["case"], r["arm"], "first"], m), shown(r, m)))]
            for r in summary["results"] if r["visit"] == "second"]
    lines += table(["Input", "Arm", "First (s)", "Second (s)", "First (tokens/s)", "Second (tokens/s)"], rows, 2)

    lines += ["## Replies", ""]
    exact = [r for r in summary["results"] if FOUND[r["case"]].group in ("sweep", "pair", "scale")]
    require(not any(p is not None for r in exact for v in r["parts_at"] for p in v), "Equal code replies")
    lines += ["Every reply to the coding prompts of 10K to 110K equals the stock reference, token by token. The others part here, by the rounding of each engine or of a joint pass:", ""]
    rows = [[point(r["case"]), called(r["arm"], r["case"]), "first study", str(i + 1), str(n + 1), str(p)] for r in summary["results"] if r["group"] == "text" and r["visit"] == "first"
            for i, v in enumerate(r["parts_at"]) for n, p in enumerate(v) if p is not None]
    rows += [[point(r["case"]), called(r["arm"], r["case"]), f"{called(FOUND[r['case']].arms[0], r['case'])}, round 1", str(r["round"]), str(n + 1), str(p)] for r in summary["apart"]
             for n, p in enumerate(r["parts_at"]) if p is not None]
    lines += table(["Input", "Arm", "Compared with", "Round", "Request", "First different token"], rows, 3) if rows else ["No reply parts.", ""]

    lines += ["## Drafts", ""]
    rows = []
    for r in summary["results"]:
        if ACCEPTED in r["stats"] and r["visit"] == "first" and FOUND[r["case"]].single:
            d = r["drafts"][0]
            rows.append([size(r["case"]), called(r["arm"], r["case"]), *(f"{d[k]:,}" for k in ("verifications", "proposed", "accepted")),
                         number(r["stats"][ACCEPTED]["middle"]), "all" if r["shared_tokens"] is None else f"first {r['shared_tokens']}"])
    lines += table(["Input", "Arm", "Verifications", "Proposed", "Accepted", "Accepted per verification", "Tokens counted"], rows, 2)

    lines += ["## Repeatability", "", "The distance between the two rounds of a point, on the first request.", ""]
    rows = []
    for metric in BETTER:
        apart = sorted(((r["stats"][metric]["high"] - r["stats"][metric]["low"]) / r["stats"][metric]["middle"], r["case"], r["arm"])
                       for r in summary["results"] if r["visit"] == "first")
        rows.append([METRICS[metric][0], str(len(apart)), f"{apart[len(apart) // 2][0]:.1%}", f"{apart[-1][0]:.1%}", f"{called(apart[-1][2], apart[-1][1])}, {point(apart[-1][1])}"])
    lines += table(["Metric", "Points", "Median", "Largest", "Largest at"], rows)

    lines += ["## The machine", "", f"High Power mode, fan at its maximum, {summary['compiler']}. Lowest and highest value over the accepted requests.", ""]
    forms = (("start_c", "{:.0f}"), ("mhz", "{:,.0f}"), ("clock_share", "{:.0%}"), ("gpu_c_max", "{:.0f}"), ("rpm_min", "{:,.0f}"))
    lines += table(["Engine", "Request", "Requests", "GPU at the start (°C)", "GPU clock (MHz)", "Covered by the clock", "Hottest GPU (°C)", "Slowest fan (rpm)"],
                   [[r["engine"], VISIT_NAMES[r["visit"]], str(r["requests"]), *(" to ".join(form.format(v) for v in r[k]) for k, form in forms)] for r in summary["machine"]], 2)
    swapped = Counter(called(r["arm"], r["case"]) for r in summary["swapped"])
    lines += [("Processes in which the Mac wrote memory to its disk: " + ", ".join(f"{who} {n}" for who, n in sorted(swapped.items())) + ".") if swapped
              else "The Mac wrote no memory to its disk during a process.", ""]
    lines += ["## Refused processes", ""]
    if summary["refused"]:
        lines += ["These broke the [measuring rule](../../steady.md) and ran again.", ""]
        lines += table(["Input", "Arm", "Round", "Reason", "Request, refused / counted (s)", "Generation, refused / counted (tokens/s)"],
                       [[point(r["case"]), called(r["arm"], r["case"]), str(r["round"]), "; ".join(r["reasons"]),
                         *(f"{number(r[m] / scale)} / {number(index.value(r['case'], r['arm'], m) / scale)}" for m, scale in (("total_ns", 1e9), ("generation_tps", 1)))]
                        for r in summary["refused"]], 4)
    else:
        lines += ["None.", ""]
    lines += ["## Evidence", ""]
    if summary["commit"] in IN_MAIN:
        lines += [f"The Mac built `{summary['commit'][:8]}`, whose tree equals `{IN_MAIN[summary['commit']][:8]}` in main.", ""]
    lines += [
              "- [Summary](data/results/summary.json), [every value](data/results/cells.csv) and [every comparison](data/results/verdicts.json)",
              "- [Records of every process](data/evidence/volumes.json), with the state of the machine and the memory samples, and [checksums](data/SHA256SUMS)", ""]
    return "\n".join(lines)


# README ---------------------------------------------------------------------

def front(root):
    """The part of the repository README about this model: four charts in a table, each with its values at the longest prompt."""
    summary = read(root / "data/results/summary.json")
    index = Index(summary)
    dates = " to ".join(dict.fromkeys((summary["dates"][0], summary["dates"][-1])))
    value = lambda arm, metric: index.value(f"long-code-{LONG}-x1", arm, metric)
    at = f"at {LONG // 1000}K"

    def faster(arm, rival, metric, digits=1):
        own, other = value(arm, metric), value(rival, metric)
        return f"{number(own, digits)} vs. {number(other, digits)} tokens/s {at} ({100 * (own / other - 1):+.1f}%)"

    def lead(arm, case):
        """How much faster an arm with MTP generates than llama.cpp with MTP, in percent."""
        return 100 * (index.value(case, arm, "generation_tps") / index.value(case, STOCK_MTP, "generation_tps") - 1)

    captions = {
        "prefill-mtp-off": f"Prompt reading (prefill) without MTP: {faster(LWIE, STOCK, 'prefill_tps')}.",
        "generation-mtp-on": f"Generation with MTP: {faster(DEFAULT, STOCK_MTP, 'generation_tps')}, LWIE with adaptive MTP (its default) vs. llama.cpp with 4 drafts. With 4 drafts in both: {number(value(LWIE_MTP, 'generation_tps'), 1)} vs. {number(value(STOCK_MTP, 'generation_tps'), 1)} ({lead(LWIE_MTP, f'long-code-{LONG}-x1'):+.1f}%).",
        "speedup-mtp-off": f"Full-request speedup without MTP: {value(LWIE, 'speedup'):.2f}× llama.cpp {at}.",
        "speedup-mtp-on": f"Full-request speedup with MTP: LWIE with adaptive MTP {value(DEFAULT, 'speedup'):.2f}× vs. llama.cpp with 4 drafts {value(STOCK_MTP, 'speedup'):.2f}× {at}, relative to llama.cpp without MTP.",
    }
    cells = [f'<td width="50%" valign="top"><img src="{WHERE}/data/results/figures/{name}.png" alt="{captions[name]}" width="100%"><br>{captions[name]}</td>' for name, _, _ in SINGLES]
    lines = [SECTION[0], "",
             f"OmniCoder-9B Q8_0 · LWIE {summary['version']} vs. llama.cpp {STOCK_REV[:8]} · coding prompts of 10K to {LONG // 1000}K tokens · 1,024 output tokens · temperature 0 · {dates}.", "",
             "<table>", *(line for i in range(0, len(cells), 2) for line in ("<tr>", *cells[i:i + 2], "</tr>")), "</table>", "",
             "MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. **Adaptive MTP** is LWIE's default with a prediction head: it chooses the number of drafts. **MTP, 4 drafts** holds LWIE to the same four drafts as llama.cpp, to compare the engines alone.", "",
             "The advantages are particularly evident at longer contexts. In these coding replies nearly every draft is accepted, which is the best case for MTP. "
             f"LWIE's generation lead with adaptive MTP is smaller on other text: at 10K tokens, {lead(DEFAULT, 'sweep-code-10000-x1'):+.0f}% on code, {lead(DEFAULT, 'text-conversation-10000-x1'):+.0f}% on conversation and {lead(DEFAULT, 'text-prose-10000-x1'):+.0f}% on prose. "
             "The full report also covers memory, variability and parallel requests.", "",
             f"[Full performance report — LWIE vs. llama.cpp]({WHERE}/report.md) · [Method]({WHERE}/method.md) · [Reproduction]({WHERE}/reproduce.md)", ""]
    return "\n".join(lines)


def replace_section(text, section):
    start, end = f"\n{SECTION[0]}\n", f"\n{SECTION[1]}"
    require(text.count(start) == text.count(end) == 1, "README section limits")
    return text[:text.index(start) + 1] + section + text[text.index(end):]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for name, help_text in (("package", "WORK RELEASE"), ("reproduce", "RELEASE OUTPUT"), ("report", "SERIES REPORT.md"), ("readme", "SERIES README.md")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("source", type=Path)
        p.add_argument("target", type=Path)
    args = cli.parse_args()
    if args.action in ("package", "reproduce"):
        dict(package=package, reproduce=reproduce)[args.action](args.source, args.target)
    elif args.action == "report":
        args.target.write_text(report(args.source), encoding="utf-8")
    else:
        args.target.write_text(replace_section(args.target.read_text(encoding="utf-8"), front(args.source)), encoding="utf-8")

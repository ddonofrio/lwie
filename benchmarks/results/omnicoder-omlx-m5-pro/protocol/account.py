"""Turn the records into values, charts, the report and the two charts of the front page.

  account.py gather WORK SESSION...    one work folder from the sessions, the earliest first. The last one has LWIE
  account.py package WORK RELEASE      evidence without private data, values and charts
  account.py reproduce RELEASE OUTPUT  rebuild and compare every published value
  account.py report SERIES REPORT.md
  account.py readme SERIES README.md
"""

import argparse
import csv
import shutil
import tempfile
from pathlib import Path
from statistics import median

import beside
from beside import ARMS, CASES, DEFAULT, FOUND, LWIE, OMLX, OMLX_MTP, RAISED, ROUNDS, WARM, WIDE, WIDE_MTP, arms
import charts
from archive import pack, unpack
from publish import PRIVATE, number, table
from release import checksums, compare
from results import Index
from tools.metrics import require
from tools.validate import read, write

WHERE = "benchmarks/results/omnicoder-omlx-m5-pro"
SECTION = "### Qwen3.5 (OmniCoder-9B) — LWIE vs. oMLX"
NEXT = "\nEvery other speed figure"
# The measured commit went into main with an equal tree, under this name.
IN_MAIN = {"887809e845725d8b780b1d5a01750c46d7fdbc43": "fb37050a8a72e28e221bddad1d372e86da663d0d"}
OMLX_COMMIT = "f3787d13"
GIB = 2**30
METRICS = dict(total_ns=("Whole request", "s", 1e9, -1), ttft_ns=("First token", "s", 1e9, -1), generation_tps=("Generation", "tokens/s", 1, 1),
               prompt_peak=("Memory in the prompt, peak", "GiB", GIB, -1), reply_peak=("Memory in the reply, peak", "GiB", GIB, -1))
SPEED = ("ttft_ns", "generation_tps", "total_ns")
MEMORY = ("prompt_peak", "reply_peak")
NAMES = {LWIE: "LWIE", DEFAULT: "LWIE · adaptive MTP", OMLX: "oMLX", OMLX_MTP: "oMLX · adaptive MTP",
         WIDE: "oMLX, raised memory limit", WIDE_MTP: "oMLX · adaptive MTP, raised memory limit"}
# Each arm of LWIE meets both memory limits of oMLX with the same use of drafts.
PAIRS = ((LWIE, OMLX), (LWIE, WIDE), (DEFAULT, OMLX_MTP), (DEFAULT, WIDE_MTP))
LENGTHS = [c for c in CASES if c.group in ("sweep", "long")]
KINDS = [next(c for c in CASES if c.kind == kind and c.tokens == 10_000) for kind in ("code", "prose", "conversation")]
GREEN, ORANGE = "#2f7d4f", charts.ORANGE
# The report has one value of oMLX for each cell: the better one of its two memory limits.
BEST, BEST_MTP = "omlx-best", "omlx-best-mtp"
LIMITS = {BEST: (OMLX, WIDE), BEST_MTP: (OMLX_MTP, WIDE_MTP)}
PANELS = (("MTP off", (BEST, LWIE)), ("MTP on", (BEST_MTP, DEFAULT)))
LINES = (
    ("generation", "Generation speed", "generation_tps", "Tokens per second", 1, LENGTHS, charts.INPUT),
    ("request", "Whole request", "total_ns", "Seconds, lower is better", 1e9, LENGTHS, charts.INPUT),
    ("first-token", "Time to first token", "ttft_ns", "Seconds, lower is better", 1e9, LENGTHS, charts.INPUT),
    ("speedup", "Full-request speedup", "speedup", "Speed, oMLX without MTP = 1", 1, LENGTHS, charts.INPUT),
    ("memory-prompt", "Memory while the prompt is read, peak", "prompt_peak", "Wired memory (GiB)", GIB, LENGTHS, charts.INPUT),
    ("memory-reply", "Memory while the reply is written, peak", "reply_peak", "Wired memory (GiB)", GIB, LENGTHS, charts.INPUT),
)
SINGLES = (("generation-mtp-on", "generation", 1), ("request-mtp-on", "request", 1))
NOTES = {
    "generation": "The last point is a prompt of 125K. The coding prompts accept nearly every draft.",
    "speedup": "1 is oMLX without MTP, with its default memory limit.",
    "memory-prompt": "The wired memory of the Mac above its level before the process.",
}


# What each chart of the front page needs to be read alone
ALONE = "Multi-token prediction (MTP) guesses the next tokens, called drafts, and checks them in one pass.\nBoth engines choose the number of drafts."


def better(index, name, metric, best):
    """The form of oMLX that has the better value of a metric at a case."""
    found = [a for a in LIMITS[best] if index.stat(name, a, metric)]
    up = metric == "speedup" or METRICS[metric][3] > 0
    return (max if up else min)(found, key=lambda a: index.value(name, a, metric)) if found else None


def joined(index):
    """The index with the better values of oMLX as two more arms."""
    for case in CASES:
        for best in LIMITS:
            forms = {m: better(index, case.name, m, best) for m in (*METRICS, "speedup")}
            stats = {m: index.stat(case.name, form, m) for m, form in forms.items() if form}
            if stats:
                index.rows[case.name, best, "first"] = dict(stats=stats)
    return index


def title_of(whole, panel):
    return f"{next(s[1] for s in LINES if s[0] == whole)} {'with' if panel else 'without'} MTP"


def size(name):
    case = FOUND[name]
    return f"{case.tokens // 1000}K" + ("" if case.kind == "code" else " " + case.kind)


# Sessions -------------------------------------------------------------------

def gather(work, sessions):
    """Number the rounds of a point through all sessions, in their order."""
    require(not work.exists(), "A fresh work folder")
    setups = [read(s / "setup.json") for s in sessions]
    require(all({k: v for k, v in one.items() if k != "series"} == {k: v for k, v in setups[0].items() if k != "series"} for one in setups), "One oMLX, one set of weights and one rule")
    built = read(Path(setups[-1]["series"]) / "builds.json")
    write(work / "setup.json", dict(setups[0], lwie={k: built[k] for k in ("version", "commit", "system", "compiler")}))
    shutil.copytree(sessions[0] / "prompts", work / "prompts")
    last = {}
    for session in sessions:
        numbers = {}
        for run in sorted((session / "runs").glob("*/record.json")):
            record = read(run)
            if record["arm"] not in ARMS and session != sessions[-1]:
                continue
            point = record["case"], record["arm"]
            number = numbers.setdefault((*point, record["round"]), last.get(point, 0) + 1)
            last[point] = number
            name = f"{number}-{record['case']}-{record['arm']}-{record['attempt']}"
            shutil.copytree(run.parent, work / "runs" / name)
            write(work / "runs" / name / "record.json", dict(record, round=number))
            (work / "conditions/runs").mkdir(parents=True, exist_ok=True)
            for kind in ("before.json", "samples.jsonl"):
                shutil.copyfile(session / "conditions/runs" / f"{run.parent.name}.{kind}", work / "conditions/runs" / f"{name}.{kind}")


# Values ---------------------------------------------------------------------

def described(values):
    return dict(n=len(values), middle=median(values), low=min(values), high=max(values))


def summarize(work):
    setup = read(work / "setup.json")
    ours = setup["lwie"]
    runs = [beside.observe(work, p.parent) for p in sorted((work / "runs").glob("*/record.json"))]
    counted = {}
    for run in runs:
        if run["accepted"]:
            require(counted.setdefault((run["case"], run["arm"].removesuffix(WARM)), {}).setdefault(run["round"], run) is run, "One counted process for each point and round")
    for case in CASES:
        for arm in arms(case):
            require(len(counted.get((case.name, arm), ())) >= ROUNDS, f"Every round of {case.name} {arm}")
    rows, metrics = [], tuple(METRICS)
    for case in CASES:
        # The first session has the raised limit at every length, once where it changes nothing.
        for arm in (LWIE, DEFAULT, *ARMS):
            if (case.name, arm) not in counted:
                continue
            both = [run for _, run in sorted(counted[case.name, arm].items())]
            # A point has values only if every round came to its end. `outcomes` keeps each round of the others.
            rows.append(dict(case=case.name, group=case.group, kind=case.kind, tokens=case.tokens, arm=arm, visit="first", read=next((r["input"] for r in both if r["finished"]), None),
                             outcomes=[] if all(r["finished"] for r in both) else [{k: r[k] for k in ("round", "finished", "ttft_ns", "total_ns", "generation_tps", "given_up_ns", "above")} for r in both],
                             stats={m: described([r[m] for r in both]) for m in metrics} if all(r["finished"] for r in both) else {}, same_reply=[r["same_reply"] for r in both],
                             slowed=[r["slowed"] for r in both], above=[r["above"] for r in both], drafts=[r["drafts"] for r in both]))
    found = {(r["case"], r["arm"]): r for r in rows}
    for row in rows:
        base = found.get((row["case"], OMLX))
        if base and base["stats"] and row["stats"]:
            base, own = base["stats"]["total_ns"]["middle"], row["stats"]["total_ns"]
            row["stats"]["speedup"] = dict(n=own["n"], middle=base / own["middle"], low=base / own["high"], high=base / own["low"])
    texts = {}
    for case in CASES:
        said = {r["text"] for arm in ARMS for r in counted.get((case.name, arm), {}).values() if r["finished"]}
        texts[case.name] = len(said)
    machine = {}
    for run in (r for point in counted.values() for r in point.values()):
        machine.setdefault("oMLX" if run["arm"].startswith("omlx") else "LWIE", []).append(dict(run["verdict"], start_c=run["start_c"]))
    return dict(
        schema=1, omlx=setup["version"], native=setup["native"], packages=setup["packages"], weights=setup["weights"], version=ours["version"],
        commit=ours["commit"], system=ours["system"], compiler=ours["compiler"], synthetic=setup.get("synthetic", False), rounds={who: [min(n), max(n)] for who, group in (("lwie", (LWIE, DEFAULT)), ("omlx", (OMLX, OMLX_MTP)), ("raised", (WIDE, WIDE_MTP))) for n in [[len(v) for (_, arm), v in counted.items() if arm in group]]},
        processes=len(runs),
        dates=sorted({r["at"][:10] for r in runs}), results=rows, texts=texts,
        swapped=sorted({(r["case"], r["arm"], r["round"], r["swapped_pages"]) for r in runs if r["accepted"] and r["swapped_pages"]}),
        refused=[dict(case=r["case"], arm=r["arm"].removesuffix(WARM), round=r["round"], reasons=sorted(set(r["reasons"])), total_ns=r["total_ns"]) for r in runs if not r["accepted"]],
        machine=[dict(engine=who, requests=len(seen), **{k: [min(r[k] for r in seen if k in r), max(r[k] for r in seen if k in r)]
                                                       for k in ("start_c", "mhz", "clock_share", "gpu_c_max", "rpm_min")}) for who, seen in sorted(machine.items())])


def verdicts(summary):
    """LWIE beside oMLX at every point: ahead, behind, or level where the two ranges meet."""
    index, out = Index(summary), []
    for case in CASES:
        for arm, rival in PAIRS:
            for metric, (_, _, _, sign) in METRICS.items():
                own, other = index.stat(case.name, arm, metric), index.stat(case.name, rival, metric)
                if own and other:
                    lead = sign * (own["middle"] / other["middle"] - 1)
                    apart = own["low"] > other["high"] or own["high"] < other["low"]
                    out.append(dict(case=case.name, arm=arm, rival=rival, metric=metric, lwie=own["middle"], omlx=other["middle"], lead=lead,
                                    result="level" if not apart else "ahead" if lead > 0 else "behind"))
    return out


def draw(summary, out):
    """The charts of the Qwen3.5 series with oMLX in green."""
    look = {BEST: (GREEN, "-", "o"), BEST_MTP: (GREEN, "-", "o"), LWIE: (ORANGE, "-", "s"), DEFAULT: (ORANGE, "-", "s")}
    names = NAMES | {BEST: NAMES[OMLX], BEST_MTP: NAMES[OMLX_MTP]}

    alone = {}

    def frame(title, s, panels):
        few, many = alone.get(title, (s["rounds"]["raised"][0], s["rounds"]["omlx"][1]))
        fig, axs = charts.plt.subplots(1, panels, figsize=(12.5 if panels > 1 else 9, 5.4), squeeze=False, sharey=True)
        fig.subplots_adjust(left=0.075 if panels > 1 else 0.1, right=0.975, top=0.77, bottom=0.21, wspace=0.09)
        fig.text(0.03, 0.925, title, weight="bold", fontsize=17, color=charts.INK)
        fig.text(0.03, 0.87, f"OmniCoder-9B, 8 bits · Mac mini, M5 Pro · LWIE {s['version']} ({s['rounds']['lwie'][0]} rounds), oMLX {s['omlx']} ({few} to {many}{' rounds' if title in alone else ''}) · {s['dates'][-1]}"
                 + (" · SYNTHETIC" if s["synthetic"] else ""), fontsize=10, color=charts.SOFT)
        return fig, axs[0]

    charts.frame = frame
    charts.legend_of = lambda arm, cases: (names[arm], look[arm], False)
    out.mkdir(parents=True)
    index = joined(Index(summary))
    for spec in LINES:
        charts.line(index, summary, spec, out, PANELS)
    for name, whole, panel in SINGLES:
        spec = next(s for s in LINES if s[0] == whole)
        # Of oMLX a chart shows the better memory limit alone, so it names the rounds of those values.
        shown = [index.stat(c.name, PANELS[panel][1][0], spec[2]) for c in LENGTHS]
        alone[title_of(whole, panel)] = [f(s["n"] for s in shown if s) for f in (min, max)]
        charts.line(index, summary, (name, title_of(whole, panel), *spec[2:]), out, PANELS[panel:panel + 1], ALONE)
    charts.bar(index, summary, ("texts-generation", "Generation speed by kind of text", "generation_tps", "Tokens per second", 1, KINDS, "One request of 10K", PANELS[1:]), out)


def generate(work, out):
    out.mkdir(parents=True)
    summary = summarize(work)
    write(out / "summary.json", summary)
    write(out / "verdicts.json", verdicts(summary))
    with (out / "cells.csv").open("w", newline="", encoding="utf-8") as f:
        writer, metrics = csv.writer(f, lineterminator="\n"), (*METRICS, "speedup")
        writer.writerow(["case", "arm", "input_tokens", "tokens_read", "rounds", *(f"{m}_{k}" for m in metrics for k in ("middle", "low", "high"))])
        for r in summary["results"]:
            writer.writerow([r["case"], r["arm"], r["tokens"], r["read"] or "", r["stats"].get("total_ns", {}).get("n", 0),
                             *(r["stats"].get(m, {}).get(k, "") for m in metrics for k in ("middle", "low", "high"))])
    draw(summary, out / "figures")
    return summary


# Evidence -------------------------------------------------------------------

def package(work, release):
    require(not release.exists(), "A fresh release folder")
    with tempfile.TemporaryDirectory() as tmp:
        folder, out = Path(tmp).resolve(), []
        for path in [work / "setup.json", *(p for part in ("prompts", "runs", "conditions/runs") for p in sorted((work / part).rglob("*")) if p.is_file())]:
            target = folder / path.relative_to(work)
            if path.suffix == ".txt" and path.parent.name == "prompts":
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.name == "setup.json":
                write(target, {k: v for k, v in read(path).items() if k not in ("series", "omlx", "plain", "mtp", "prompts")})
            elif path.name == "server.txt":
                target = target.with_suffix(".json")
                write(target, path.read_text().splitlines())
            elif path.name.endswith(".before.json"):
                write(target, {k: v for k, v in read(path).items() if k not in PRIVATE})
            else:
                shutil.copyfile(path, target)
            out.append(target)
        pack(folder, release / "evidence", out)
    rebuild(release, release / "results")
    (release / "SHA256SUMS").write_text(checksums(release))


def rebuild(release, destination):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve() / "work"
        unpack(release / "evidence", work)
        for path in work.glob("runs/*/server.json"):
            path.with_suffix(".txt").write_text("\n".join(read(path)) + "\n")
        generate(work, destination)


def reproduce(release, destination):
    require((release / "SHA256SUMS").read_text() == checksums(release), "Release checksums")
    rebuild(release, destination)
    compare(release / "results", destination)


# Text -----------------------------------------------------------------------

def shown(value, metric):
    return number(value / METRICS[metric][2])


def comparison(summary, found, arm, best, metrics):
    """One row for each input, with LWIE, the better value of oMLX and the change."""
    index, lead = Index(summary), {(v["case"], v["arm"], v["rival"], v["metric"]): v for v in found}
    rows = []
    for case in CASES:
        if not index.stat(case.name, arm, "total_ns") or LIMITS[best][0] not in arms(case):
            continue
        cells = [size(case.name)]
        for m in metrics:
            cells.append(shown(index.value(case.name, arm, m), m))
            v = lead[case.name, arm, better(index, case.name, m, best), m]
            cells.append(f"{shown(v['omlx'], m)} ({100 * (v['lwie'] / v['omlx'] - 1):+.1f}%{', level' if v['result'] == 'level' else ''})")
        rows.append(cells)
    return table(["Input"] + [f"{who} · {METRICS[m][0]} ({METRICS[m][1]})" for m in metrics for who in ("LWIE", "oMLX")], rows)


def report(root):
    summary, found = read(root / "data/results/summary.json"), read(root / "data/results/verdicts.json")
    index = Index(summary)
    dates = " to ".join(dict.fromkeys((summary["dates"][0], summary["dates"][-1])))
    rounds = lambda who: " to ".join(map(str, dict.fromkeys(summary["rounds"][who])))
    commit = IN_MAIN.get(summary["commit"], summary["commit"])
    out = [f"# LWIE {summary['version']} beside oMLX: Qwen3.5", ""]
    if summary["synthetic"]:
        out += ["**Rehearsal on synthetic values. No number here is a measurement.**", ""]
    out += [f"OmniCoder-9B in 8 bits on a Mac mini with Apple M5 Pro and 24 GiB, {summary['system']}. {summary['processes']} processes of LWIE and oMLX {summary['omlx']}, {dates}, all under the same checks. LWIE has {rounds('lwie')} rounds at each point, oMLX {rounds('omlx')}, and oMLX with its memory limit raised {rounds('raised')}. Temperature 0, fan at its maximum and the same wait for a cool GPU for both engines. Both answer the same short request before the timed one. Every reply has 1,024 tokens. Each value is the median of its rounds, and its line joins the lowest and the highest.", "",
            f"[Method and differences](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [LWIE {commit[:8]}](https://github.com/ddonofrio/lwie/commit/{commit}) · [oMLX {OMLX_COMMIT}](https://github.com/jundot/omlx/commit/{OMLX_COMMIT})", "",
            "Each value of oMLX in the charts and in the tables of speed and memory is the better one of its two memory limits. The [method](method.md#the-values-of-omlx) explains them. With MTP the charts show LWIE as an application loads it, with adaptive MTP.", ""]
    base = "data/results/figures/"
    for name, title, *_ in (*LINES, ("texts-generation", "Generation speed by kind of text")):
        out += [f"## {title}", "", *([NOTES[name], ""] if name in NOTES else []), f"![{title}]({base}{name}.png)", "", f"[CSV]({base}{name}.csv) · [SVG]({base}{name}.svg)", ""]
    out += ["## One setting alone", "", "The two charts of the front page, with the values of the charts above.", ""]
    for name, whole, panel in SINGLES:
        title = title_of(whole, panel)
        out += [f"![{title}]({base}{name}.png)", "", f"[CSV]({base}{name}.csv) · [SVG]({base}{name}.svg)", ""]
    pairs = ((LWIE, BEST, "Without MTP"), (DEFAULT, BEST_MTP, "With MTP, LWIE with adaptive MTP, its default"))
    for title, metrics in (("Speed in numbers", SPEED), ("Memory in numbers", MEMORY)):
        out += [f"## {title}", "", "The change is that of LWIE against oMLX. `level` marks points where the ranges of the two engines meet.", ""]
        for arm, best, name in pairs:
            out += [f"**{name}**", "", *comparison(summary, found, arm, best, metrics)]
    out += ["## Points where LWIE does not lead", ""]
    rest = [v for v in found if v["result"] != "ahead"]
    heavy = [v for v in rest if v["metric"] in MEMORY and v["result"] == "behind"]
    if heavy:
        most = max(heavy, key=lambda v: v["lwie"] - v["omlx"])
        out += [f"LWIE sets aside the memory of a context of 131,072 tokens for a prompt of any length, so its use stays nearly level from the shortest prompt to the longest. oMLX's grows with the prompt. So LWIE uses more on short prompts and less on long ones. The largest difference is {(most['lwie'] - most['omlx']) / GIB:.2f} GiB, at {size(most['case'])}, {METRICS[most['metric']][0].lower()}, beside {NAMES[most['rival']]}.", ""]
    out += [f"{len(rest)} of {len(found)} [comparisons](data/results/verdicts.json): {sum(v['metric'] in SPEED for v in rest)} of speed and {sum(v['metric'] in MEMORY for v in rest)} of memory. Here LWIE meets each memory limit of oMLX on its own.", ""] if rest else [f"None of the {len(found)} comparisons.", ""]
    if rest:
        out += table(["Input", "Metric", "LWIE", "Rival", "LWIE's value", "oMLX's value", "Result"],
                     [[size(v["case"]), METRICS[v["metric"]][0], NAMES[v["arm"]], NAMES[v["rival"]], f"{shown(v['lwie'], v['metric'])} {METRICS[v['metric']][1]}",
                       f"{shown(v['omlx'], v['metric'])} {METRICS[v['metric']][1]}", v["result"]] for v in rest], 4)
    out += ["## oMLX's memory limit", "", "How often oMLX's log says that it made its prompt blocks smaller, and how many blocks ran above its limit, in each round.", ""]
    out += table(["Input", "Arm", "Blocks made smaller", "Blocks above the limit"],
                 [[size(r["case"]), NAMES[r["arm"]], " and ".join(map(str, r["slowed"])), " and ".join(map(str, r["above"]))]
                  for r in summary["results"] if any((*r["slowed"], *r["above"]))], 2)
    out += ["## Replies", ""]
    differ = [size(r["case"]) + ", " + NAMES[r["arm"]] for r in summary["results"] if r.get("same_reply") and False in r["same_reply"]]
    out += ["The replies of both engines are compared as text, in every round, with the stock reply of the first study, which exists for every prompt but the one of 125K. " +
            ("These differ: " + "; ".join(differ) + "." if differ else "Every one is equal, over the shorter of the two texts."), ""]
    several = [f"{size(k)} ({v} texts)" for k, v in summary["texts"].items() if v > 1]
    out += ["oMLX's own replies to one prompt " + ("differ among its forms or rounds at " + ", ".join(several) + "." if several else "are equal in every form and round."), ""]
    out += ["## Repeatability", "", "The distance between the lowest and the highest round of a point, where it has more than one.", ""]
    rows = []
    for who in ("LWIE", "oMLX"):
        for metric in METRICS:
            apart = sorted(((r["stats"][metric]["high"] - r["stats"][metric]["low"]) / r["stats"][metric]["middle"], r["case"], r["arm"]) for r in summary["results"]
                           if r["arm"].startswith(who.lower()) and r["stats"] and r["stats"][metric]["n"] > 1)
            rows.append([who, METRICS[metric][0], str(len(apart)), f"{apart[len(apart) // 2][0]:.1%}", f"{apart[-1][0]:.1%}", f"{NAMES[apart[-1][2]]}, {size(apart[-1][1])}"])
    out += table(["Engine", "Metric", "Points", "Median", "Largest", "Largest at"], rows, 2)
    out += ["## The machine", "", "High Power mode, fan at its maximum for every engine. Lowest and highest value over the accepted requests.", ""]
    forms = (("start_c", "{:.0f}"), ("mhz", "{:,.0f}"), ("clock_share", "{:.0%}"), ("gpu_c_max", "{:.0f}"), ("rpm_min", "{:,.0f}"))
    out += table(["Engine", "Requests", "GPU at the start (°C)", "GPU clock (MHz)", "Covered by the clock", "Hottest GPU (°C)", "Slowest fan (rpm)"],
                 [[r["engine"], str(r["requests"]), *(" to ".join(form.format(v) for v in r[k]) for k, form in forms)] for r in summary["machine"]])
    out += [f"The Mac wrote memory to its disk in {len(summary['swapped'])} of the counted processes.", "", "## Refused processes", ""]
    if summary["refused"]:
        out += ["These broke the [measuring rule](../../steady.md) and ran again.", ""]
        out += table(["Input", "Arm", "Round", "Reason", "Request (s)"], [[size(r["case"]), NAMES[r["arm"]], str(r["round"]), "; ".join(r["reasons"]), number(r["total_ns"] / 1e9)] for r in summary["refused"]], 4)
    else:
        out += ["None.", ""]
    out += ["## Evidence", ""]
    if summary["commit"] in IN_MAIN:
        out += [f"The Mac built `{summary['commit'][:8]}`, whose tree equals `{commit[:8]}` in main.", ""]
    out += ["- [Summary](data/results/summary.json), [every value](data/results/cells.csv) and [every comparison](data/results/verdicts.json)",
            "- [Records of every process](data/evidence/volumes.json), with the state of the machine and the memory samples, and [checksums](data/SHA256SUMS)", ""]
    return "\n".join(out)


def front(root):
    """The part of the repository README about this comparison: two charts, each with its values at the longest prompt."""
    summary = read(root / "data/results/summary.json")
    index = Index(summary)
    # The longest prompt that oMLX answers to the end in one of its forms with MTP
    last = next(c for c in LENGTHS[::-1] if any(index.stat(c.name, a, "total_ns") for a in (OMLX_MTP, WIDE_MTP)))
    dates, at = " to ".join(dict.fromkeys((summary["dates"][0], summary["dates"][-1]))), f"at {last.tokens // 1000}K"
    value = lambda arm, metric: index.value(last.name, arm, metric)
    # Beside the better of oMLX's two memory limits.
    came = [a for a in (OMLX_MTP, WIDE_MTP) if value(a, "total_ns")]
    rate, fast = value(DEFAULT, "generation_tps"), max(value(a, "generation_tps") for a in came)
    whole, short = value(DEFAULT, "total_ns") / 1e9, min(value(a, "total_ns") for a in came) / 1e9
    captions = {
        "generation-mtp-on": f"Generation with MTP: {rate:.1f} vs. {fast:.1f} tokens/s {at} ({100 * (rate / fast - 1):+.1f}%).",
        "request-mtp-on": f"Whole request with MTP: {whole:.1f} vs. {short:.1f} s {at} ({abs(100 * (whole / short - 1)):.1f}% {'lower' if whole < short else 'higher'}; lower is better).",
    }
    cells = [f'<td width="50%" valign="top"><img src="{WHERE}/data/results/figures/{name}.png" alt="{text}" width="100%"><br>{text}</td>' for name, text in captions.items()]
    # Where a sceptic looks first: the smallest lead of a whole request, and the first token where oMLX is sooner.
    found = [v for v in verdicts(summary) if FOUND[v["case"]].kind == "code"]
    leads = sorted((-(v["lwie"] / v["omlx"] - 1), v["case"], v["arm"]) for v in found if v["metric"] == "total_ns" and v["arm"] in (LWIE, DEFAULT))
    least = {arm: next((100 * lead, size(case)) for lead, case, a in leads if a == arm) for arm in (LWIE, DEFAULT)}
    words = lambda lead, place: f"{abs(lead):.1f}% {'less' if lead > 0 else 'more'} time"
    first = sorted({FOUND[v["case"]].tokens // 1000 for v in found if v["result"] == "behind" and v["metric"] == "ttft_ns" and v["arm"] in (LWIE, DEFAULT)})
    lose = f" oMLX gives its first token sooner at {', '.join(f'{n}K' for n in first)}, in at least one of its forms." if first else ""
    beaten = lambda name, metric, best: index.value(name, DEFAULT, metric) / best(filter(None, (index.value(name, a, metric) for a in (OMLX_MTP, WIDE_MTP)))) - 1
    # The kinds of text beside each other, where the lead of the coding replies does not hold.
    at_10k = {case.kind: case.name for case in KINDS}
    gains = {kind: 100 * beaten(name, "generation_tps", max) for kind, name in at_10k.items()}
    longer = {kind: 100 * beaten(name, "total_ns", min) for kind, name in at_10k.items()}
    level = [kind for kind, gain in gains.items() if abs(gain) < 0.5]
    texts = (f"On other text LWIE's lead is much smaller. At 10K tokens its generation speed is {gains['code']:+.1f}% on code, {gains['conversation']:+.1f}% on conversation and {gains['prose']:+.1f}% on prose"
             + (f", so the two engines are practically level on {' and '.join(level)}" if level else "") + f". Its whole request takes "
             + ", ".join(f"{abs(longer[kind]):.1f}% {'less' if longer[kind] < 0 else 'more'}{' time' if kind == 'code' else ''} on {kind}" for kind in ("code", "conversation"))
             + f" and {abs(longer['prose']):.1f}% {'less' if longer['prose'] < 0 else 'more'} on prose.")
    heavy = max((v["lwie"] - v["omlx"], v["case"]) for v in verdicts(summary) if v["metric"] in MEMORY)
    memory = f" LWIE uses more memory on short prompts, by up to {heavy[0] / GIB:.1f} GiB ({size(heavy[1])}), and less on the longest ones."
    return "\n".join([
        SECTION, "", f"OmniCoder-9B, 8 bits (Q8_0 in LWIE, MLX in oMLX) · LWIE {summary['version']} vs. oMLX {summary['omlx']} · coding prompts of 10K to {LENGTHS[-1].tokens // 1000}K tokens · 1,024 output tokens · temperature 0 · {dates}.", "",
        "<table>", "<tr>", *cells, "</tr>", "</table>", "",
        f"Both engines choose their number of drafts: LWIE with adaptive MTP, its default, and oMLX with its own. OmniCoder comes without a prediction head, so both use the one of Qwen3.5-9B. The values are beside the better of oMLX's two memory limits, its default and `--memory-guard aggressive`. LWIE is timed through its SDK and oMLX through its HTTP service.", "",
        f"The coding replies accept nearly every draft, which is the best case for MTP. {texts} On the coding prompts, LWIE's smallest lead in a whole request is {words(*least[LWIE])} without MTP, at {least[LWIE][1]}, and {words(*least[DEFAULT])} with it, at {least[DEFAULT][1]}.{lose}{memory} The report lists every point where LWIE does not lead.", "",
        f"[Full performance report — LWIE vs. oMLX]({WHERE}/report.md) · [Method and differences]({WHERE}/method.md) · [Reproduction]({WHERE}/reproduce.md)", ""])


def with_section(text, section):
    """Put the part before the closing sentence of the figures, in place of an earlier one."""
    if f"\n{SECTION}\n" in text:
        start = text.index(f"\n{SECTION}\n") + 1
        text = text[:start] + text[text.index(NEXT) + 1:]
    require(text.count(NEXT) == 1, "README section limits")
    at = text.index(NEXT) + 1
    return text[:at] + section + "\n" + text[at:]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("gather", "package", "reproduce", "report", "readme"))
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path, nargs="+")
    args = cli.parse_args()
    if args.action == "gather":
        gather(args.source.resolve(), args.target)
        raise SystemExit
    args.target, = args.target
    if args.action in ("package", "reproduce"):
        dict(package=package, reproduce=reproduce)[args.action](args.source.resolve(), args.target.resolve())
    elif args.action == "report":
        args.target.write_text(report(args.source), encoding="utf-8")
    else:
        args.target.write_text(with_section(args.target.read_text(encoding="utf-8"), front(args.source)), encoding="utf-8")

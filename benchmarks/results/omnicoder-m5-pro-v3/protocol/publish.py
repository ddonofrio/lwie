"""Package the evidence, reproduce it offline and write the report and the README section."""

import argparse
import csv
import shutil
import tempfile
from pathlib import Path

from study import CANDIDATE, CONTROL_LIMITS, CONTROLS, ID, PAST, ROUNDS, SERVED, STOCK, STUDIES, VISITS, Study
from analyze import CHECKED, Index, generate, label, middle, panels
from archive import pack, review, unpack
from release import checksums, compress_records, inventory, restore_records
from tools.metrics import require
from tools.validate import HOME, read, validate, write

VISIT_NAMES = {"first": "First use", "reset": "After native reset"}
SWEEP = [f"code-{n}-1024-x1" for n in range(10_000, 110_001, 10_000)]
TITLES = dict(individual="Single request", served="Single request · ordinary load",
              pair="50K · 1 or 2 requests", scale="10K · 1 to 8 requests")
FIGURES = {
    1: ("Single-request generation", "Generation starts at the first output. Each response contributes 1,023 intervals."),
    2: ("Single vs. parallel", "One and two 50K requests share the same 51,200-position capacity per lane. The panels show generation and completed requests per hour."),
    3: ("Full-request speedup", "The published stock llama.cpp request time with MTP off, at the same input length, capacity and visit, divided by each request time. The MTP-on panels use that same reference."),
    4: ("Single-request prefill", "The clock covers formatted input processing through synchronized logits in stock and through fused greedy selection in LWIE."),
    5: ("Parallel prefill", "Input throughput uses the shared batch interval. LWIE records each lane's prefill and releases first outputs at a shared barrier."),
    6: ("End-to-end throughput", "Completed requests per hour uses the loaded batch duration from arrival to delivery. The reset visit includes native reset."),
    7: ("Scalability", "One, two, four and eight independent 10K requests share the 12,288-position capacity per lane."),
    8: ("Memory efficiency", "The denominator is peak process RSS sampled during that visit's generation interval. The published llama.cpp medians come from processes that followed another program, the state with its [lower peak](method.md#reading-the-values). Metal allocation is a separate quantity, compared in the [last section](#compared-with-v001)."),
    10: ("MTP acceptance", "The plotted estimate pools accepted proposals over actual verification calls for the 10K code and prose workloads."),
    11: ("Revision history", "The 100K request with MTP off in v0.0.1 and in the current version."),
}
FRONT = (("Prefill speed", "04-single-request-prefill", "prefill_tps", "single-request-prefill"),
         ("Generation speed", "01-single-request-generation", "generation_tps", "single-request-generation"),
         ("Full-request speedup", "03-full-request-speedup", "speedup", "full-request-speedup"))


# Evidence -------------------------------------------------------------------

LOOSE = ("admission.jsonl", "builds.json", "revisions.json", "pilot.json", "complete.json",
         "past-instrument.sha256", "current-instrument.sha256")


def package(work, release):
    require(not release.exists(), "Fresh output directory")
    for study, facts in read(work / "complete.json")["studies"].items():
        b = Study(work / "experiments" / STUDIES[study])
        require(b.sha == facts["manifest"] and len(validate(b)) == facts["visits"], "Completed study")
    evidence = release / "evidence"
    members = [work / name for name in LOOSE]
    members += [p for p in (work / "pilot").rglob("*") if p.is_file()]
    for name in STUDIES.values():
        folder, public = work / "experiments" / name, evidence / name
        public.mkdir(parents=True)
        review(folder / "experiment.json")
        shutil.copyfile(folder / "experiment.json", public / "experiment.json")
        compress_records(folder / "runs.jsonl", public / "runs.jsonl.gz")
        members += [folder / p for p in ("manifest.sha256", "figures-v1.json", "decisions.jsonl") if (folder / p).exists()]
        members += [p for part in ("evidence", "inputs") for p in (folder / part).rglob("*") if p.is_file()]
    pack(work, evidence, members)
    write(evidence / "release.json", dict(version=1, study=ID, experiments=list(STUDIES.values())))
    generate({k: Study(work / "experiments" / v) for k, v in STUDIES.items()}, release / "results")
    (release / "SHA256SUMS").write_text(checksums(release))


def reproduce(release, destination):
    require((release / "SHA256SUMS").read_text() == checksums(release), "Release checksums")
    evidence = release / "evidence"
    require(read(evidence / "release.json") == dict(version=1, study=ID, experiments=list(STUDIES.values())),
            "Supported release")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        unpack(evidence, work)
        for name in STUDIES.values():
            folder = work / "experiments" / name
            shutil.copyfile(evidence / name / "experiment.json", folder / "experiment.json")
            restore_records(evidence / name / "runs.jsonl.gz", folder / "runs.jsonl")
        generate({k: Study(work / "experiments" / v) for k, v in STUDIES.items()}, destination)
    expected, actual = inventory(release / "results"), inventory(destination)
    require(expected.keys() == actual.keys(), "Matching output tree")
    for path in expected:
        if path.endswith((".json", ".csv")):
            require(expected[path] == actual[path], "Numerical reproduction " + path)
    print(f"{sum(expected[k] == actual[k] for k in expected)} of {len(expected)} files are byte-identical.")


# Text -----------------------------------------------------------------------

def number(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def percent(value):
    return "—" if value is None else f"{100 * value:+.1f}%"


def spread(stat, scale=1.0, digits=2):
    if not stat:
        return "—"
    text = number(stat["median"] / scale, digits)
    if stat["n"] == 1:
        return text
    return f"{text} ({number(stat['minimum'] / scale, digits)} to {number(stat['maximum'] / scale, digits)})"


def table(header, rows, left=1):
    marks = ["---" if i < left else "---:" for i in range(len(header))]
    return ["| " + " | ".join(r) + " |" for r in (header, marks, *rows)] + [""]


def size(case_id):
    kind, tokens, _, lanes = case_id.split("-")
    return f"{int(tokens) // 1000}K × {lanes[1:]}" + ("" if kind == "code" else f" {kind}")


def quantity(row, digits=2):
    """A plotted value with the unit that its axis label names."""
    unit = row["unit"]
    value = number(float(row["value"]), digits)
    if unit.endswith("(×)"):
        return value + "×"
    return f"{value} {unit[unit.index('(') + 1:-1] if unit.endswith(')') else unit.lower()}"


def points(root, visit, output):
    with (root / "data/results/figures" / visit / (output + ".csv")).open() as f:
        return list(csv.DictReader(f))


def largest(rows):
    """State the values of the longest or widest workload in the first metric of a panel."""
    rows = [r for r in rows if r["metric"] == rows[0]["metric"]]
    key = max((int(r["input_tokens"]), int(r["concurrency"])) for r in rows)
    chosen = [r for r in rows if (int(r["input_tokens"]), int(r["concurrency"])) == key]
    lanes = "one request" if key[1] == 1 else f"{({2: 'two', 8: 'eight'}).get(key[1], key[1])} requests"
    return key, chosen, f"At {key[0]:,} input tokens and {lanes}, " + " and ".join(
        f"{r['label']} gives {quantity(r)}" for r in chosen) + "."


def panel(root, visit, spec, heading):
    base = f"data/results/figures/{visit}/{spec['output']}"
    rows = points(root, visit, spec["output"])
    mode = f"MTP {spec['mode']}" if spec["mode"] else heading
    out = [f"**{mode}** · [CSV]({base}.csv) · [Coverage]({base}.missing.json) · [SVG]({base}.svg)", "",
           f"![{heading} · {VISIT_NAMES[visit]} · {mode}]({base}.png)", ""]
    if spec["subset"] != "mtp":
        out += [largest(rows)[2], ""]
    return out


def folded(root, specs, heading):
    out = []
    for visit in VISITS:
        out += ["<details open>" if visit == "first" else "<details>", f"<summary>{VISIT_NAMES[visit]}</summary>", ""]
        for spec in specs:
            out += panel(root, visit, spec, heading)
        out += ["</details>", ""]
    return out


def shift(summary, place):
    """How far the machine moved from the published values, and what that does to the comparisons."""
    moved = {m: [c["change"] for c in summary["controls"] if c["metric"] == m and not c["passed"]] for m in CHECKED}
    require(all(c["measured"] for c in summary["controls"]), "Every control point measured")
    require(not moved["generation_tps"] and moved["prefill_tps"] and min(moved["prefill_tps"]) > 0
            and max(moved["total_ns"], default=-1) < 0, "A machine that only processes prompts faster")
    was = summary["versions"][PAST]
    text = (f"v{was} ran again beside the new version at four control points. It processed prompts up to "
            f"{max(moved['prefill_tps']):.1%} faster than in its published study, and its requests took up to "
            f"{-min(moved['total_ns'], default=0):.1%} less time. The cause is unknown. ")
    if place == "readme":
        return text + ("llama.cpp was not measured again, so part of LWIE's lead in prefill and request time may come "
                       "from this change. Generation speed passed every check.")
    return text + ("The llama.cpp values and the other v0.0.1 values are the published ones, so part of each gain in "
                   "prefill and request time may come from this change. Generation speed passed every check.")


def same_rounds(summary, study, case, metric, arms):
    """Values of both arms at a control point, measured in the same rounds on the first visit."""
    owner = {SERVED: "served"}
    found = {(r["owner"], r["case_id"], r["arm"], r["visit"]): r for r in summary["results"] if r["source"] == "measured"}
    return [middle(found[owner.get(arm, study), case, arm, "first"], metric) for arm in arms]


def same_change(summary, case, metric):
    """Change of the ordinary load of each version at a single-request control point."""
    old, new = same_rounds(summary, "individual", case, metric, (PAST, SERVED))
    return new / old - 1


def same_round_table(summary):
    was, now = (summary["versions"][k] for k in (PAST, CANDIDATE))
    rows = []
    for study, names in CONTROLS.items():
        for case in names:
            pairs = [("Same settings, MTP off", PAST, CANDIDATE), ("Same settings, MTP on", PAST + "-mtp", CANDIDATE + "-mtp")]
            if study == "individual":
                pairs.insert(0, ("Ordinary load", PAST, SERVED))
            for name, *arms in pairs:
                values = {m: same_rounds(summary, study, case, m, arms) for m in ("total_ns", "prefill_tps", "generation_tps")}
                rows.append([size(case), name, *(number(v / 1e9) for v in values["total_ns"]),
                             *(percent(b / a - 1) for a, b in values.values())])
    return table(["Input × lanes", "Comparison", f"{was} request (s)", f"{now} request (s)", "Request time", "Prefill", "Generation"], rows, 2)


def acceptance(summary):
    """Draft counts of the current version, each read by its name."""
    columns = {"Verifications": "verification_steps", "Proposed": "draft_tokens_proposed",
               "Accepted": "draft_tokens_accepted", "Rejected": "draft_tokens_rejected",
               "Corrections": "fallback_tokens", "Bonuses": "bonus_tokens"}
    rows = []
    for r in summary["results"]:
        if r["drafts"] and r["study"] == "individual" and r["arm"] == CANDIDATE + "-mtp" and "-10000-" in r["case_id"]:
            d = r["drafts"]
            proposed, accepted = d["draft_tokens_proposed"], d["draft_tokens_accepted"]
            require(proposed == accepted + d["draft_tokens_rejected"], "Draft balance")
            rows.append([size(r["case_id"]), VISIT_NAMES[r["visit"]], str(len(r["runs"])),
                         *(f"{d[field]:,}" for field in columns.values()), f"{accepted / proposed:.1%}"])
    return table(["Input", "Visit", "Rounds", *columns, "Accepted / proposed"], rows, 2)


def takeaways(summary, index):
    now = label(summary, CANDIDATE)
    lines = ["## What the measurements show", "",
             "These results use the first visit of each loaded coding request with MTP enabled at a fixed depth of four, except where stated.", ""]

    def pair(study, case, metric, scale=1.0, digits=2):
        return [number(v / scale if v else None, digits) for v in
                (index.value(study, case, arm + "-mtp", metric) for arm in (STOCK, CANDIDATE))]

    for case in (SWEEP[0], SWEEP[-1]):
        a, b = pair("individual", case, "total_ns", 1e9, 3)
        c, d = pair("individual", case, "generation_tps")
        lines.append(f"- **{size(case)}.** The request took {a} s in llama.cpp and {b} s in {now}. "
                     f"Generation ran at {c} and {d} tokens/s.")
    for study, case, title in (("pair", "code-50000-1024-x2", "Two concurrent 50K prompts"),
                               ("scale", "code-10000-1024-x8", "Eight concurrent 10K prompts")):
        a, b = pair(study, case, "generation_tps")
        lines.append(f"- **{title}.** Aggregate generation ran at {a} tokens/s in llama.cpp and {b} tokens/s in {now}.")
    for case in CONTROLS["individual"]:
        x, y = (same_change(summary, case, m) for m in ("total_ns", "generation_tps"))
        lines.append(f"- **{size(case)}, ordinary load against v0.0.1 in the same rounds.** Request time changed by {percent(x)} and "
                     f"generation speed by {percent(y)}. [Same rounds](#same-rounds)")
    a, b = same_rounds(summary, "individual", SWEEP[9], "generation_tps", (PAST + "-mtp", CANDIDATE + "-mtp"))
    if b < a:
        lines.append(f"- **{size(SWEEP[9])}, fixed-depth MTP against v0.0.1.** Generation is slower: {number(b)} tokens/s against "
                     f"{number(a)} for v0.0.1 in the same rounds. The likely cause is that the current version leaves out the matrix "
                     "attention reader when a prediction head is loaded, which keeps outputs equal to plain steps. No run isolates it. "
                     "[Journal](../../../.agents/investigations/stock-02.md)")
    return lines + [""]


def report(root):
    summary = read(root / "data/results/summary.json")
    index = Index(summary)
    head = read(root / f"data/evidence/{ID}/experiment.json")
    now, was = (summary["versions"][k] for k in (CANDIDATE, PAST))
    dates = " to ".join(dict.fromkeys(summary["dates"][:1] + summary["dates"][-1:]))
    published = summary["published_dates"][0]
    good = summary["machine_unchanged"]
    lines = [f"# LWIE {now} benchmark report", ""]
    if summary["synthetic"]:
        lines += ["**Rehearsal on synthetic values. No number here is a measurement.**", ""]
    lines += [
        f"**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report repeats the [v0.0.1 study](../omnicoder-m5-pro-v2/report.md) on LWIE {now} and [compares it with v0.0.1](#compared-with-v001). It covers loaded, greedy requests through the public Rust SDK, with 1,024 output tokens per lane. Generated IDs and decoded bytes are checked against the stock llama.cpp reference. First use and native reset are reported separately.",
        "", "[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #57](https://github.com/ddonofrio/lwie/issues/57)", ""]
    if not good:
        lines += [f"**Read the comparisons with this limit.** {shift(summary, 'report')} [Control points](#control-points)", ""]
    lines += takeaways(summary, index)
    lines += ["## Scope", "",
              f"The test host was a {head['hardware']['device']} with a 15-core Apple M5 Pro CPU, a 16-core GPU, 24 GiB of unified memory and {head['environment']['os']}. LWIE used {head['engines'][CANDIDATE]['compiler']}. Results apply to these frozen inputs, capacities, builds and dispatch settings.", ""]
    rows = []
    for arm, text in ((STOCK, "Published values"), (PAST, "Published values, with control points measured again"),
                      (CANDIDATE, "Measured")):
        when = dates if arm == CANDIDATE else published
        n = f"{ROUNDS} per point" if arm == CANDIDATE else "8 at 10K and 20K code, 1 elsewhere"
        rows.append([label(summary, arm), f"`{summary['revisions'][arm][:8]}`", text, when, n])
    lines += table(["Engine", "Revision", "Source", "Date (UTC)", "Rounds"], rows, 4)
    counts = [[TITLES[k], f"`{v['experiment_id']}`", str(v["visits"]), str(v["excluded"]), str(v["statuses"].get("mismatch", 0))]
              for k, v in summary["studies"].items()]
    lines += table(["Study", "Experiment", "Visits", "Excluded", "Divergent"], counts, 2)
    lines += ["New points show the midpoint of two rounds. Whiskers and parentheses span the smallest and largest observation. All values are descriptive.", "",
              "## Observed timings", ""]
    rows = []
    for study, case in (("individual", SWEEP[0]), ("individual", SWEEP[9]), ("pair", "code-50000-1024-x2"), ("scale", "code-10000-1024-x8")):
        for visit in VISITS:
            for arm in (STOCK, CANDIDATE, PAST, SERVED, STOCK + "-mtp", CANDIDATE + "-mtp", PAST + "-mtp"):
                row = index.row(study, case, arm, visit)
                if row and row["stats"]:
                    rows.append([size(case), VISIT_NAMES[visit], label(summary, arm), str(len(row["runs"])),
                                 *(spread(row["stats"].get(m), 1e9, 3) for m in ("total_ns", "ttft_ns", "first_interval_ns", "generation_ns"))])
    lines += table(["Input × lanes", "Visit", "Arm", "Rounds", "Request (s)", "First token (s)", "First output gap (s)", "Generation (s)"], rows, 3)

    diverged = [r for r in summary["results"] if r["diagnostic"]]
    lines += ["## Output parity", ""]
    if diverged:
        lines += ["These outputs differ from the stock reference. Their timings stay out of every panel, and their attempts remain in the ledger. The v0.0.1 study [examined the 10K conversation](../omnicoder-m5-pro-v2/report.md#conversation-parity-diagnostic), which diverged at output token 770.", ""]
        rows = []
        for r in diverged:
            first = r["diagnostic"][0]["first_mismatch"]
            rows.append([size(r["case_id"]), label(summary, r["arm"]), VISIT_NAMES[r["visit"]],
                         f"{len(r['diagnostic'])} of {len(r['runs'])}", f"{first['unit']} {first['index']}"])
        lines += table(["Input × lanes", "Arm", "Visit", "Divergent rounds", "First difference"], rows, 3)
    else:
        lines += ["Every measured output matched the stock reference in all its IDs and bytes.", ""]

    specs = panels(read(HOME / "schemas/figures-v1.json"))
    for n, (title, text) in FIGURES.items():
        lines += [f"## {title}", "", f"**Figure {n}.** {text}", ""]
        lines += folded(root, [s for s in specs if s["number"] == n], title)
        if n == 10:
            lines += [f"Draft counts of {now}. The published counts of the other arms are in the [v0.0.1 report](../omnicoder-m5-pro-v2/report.md#mtp-acceptance).", ""]
            lines += acceptance(summary)

    lines += ["## Compared with v0.0.1", "",
              f"LWIE {now} against LWIE {was}. Request time falls when the change is negative. The rates rise when it is positive. v0.0.1 supplies its published values, except in the first table. The [control points](#control-points) check them on today's machine.", "",
              "### Same rounds", "",
              "Both versions ran in these rounds at the control points, so the machine conditions are equal. First use. Prefer these changes to the ones against published values, which also contain the change of the machine.", ""]
    lines += same_round_table(summary)
    lines += [
              "### Ordinary load", "",
              f"What an application gets without choosing options. v0.0.1 loaded the model alone. {now} finds the prediction head beside it, drafts at a depth it chooses and holds the head in memory. Prefix copies are off here, which changes the [shared prompt blocks](method.md#arms) of a default load.", ""]
    lines += changes(index, SERVED, PAST)
    lines += folded(root, [s for s in specs if s["output"].startswith("compare-default")], "Ordinary load")
    for suffix, name in (("", "off"), ("-mtp", "on")):
        lines += [f"### Same settings, MTP {name}", ""]
        lines += changes(index, CANDIDATE + suffix, PAST + suffix)
        rows = []
        for study, case in [("pair", f"code-50000-1024-x{n}") for n in (1, 2)] + [("scale", f"code-10000-1024-x{n}") for n in (1, 2, 4, 8)]:
            pair = [index.value(study, case, arm + suffix, "generation_tps") for arm in (PAST, CANDIDATE)]
            rows.append([size(case), *map(number, pair), *(percent(index.change(study, case, CANDIDATE + suffix, PAST + suffix, m))
                                                         for m in ("generation_tps", "prefill_tps", "total_ns"))])
        lines += ["Concurrent requests, first use.", ""]
        lines += table(["Input × lanes", f"{was} (tokens/s)", f"{now} (tokens/s)", "Generation", "Prefill", "Request time"], rows)
        chosen = [s for s in specs if s["output"].startswith("compare-") and s["mode"] == name]
        lines += folded(root, chosen, "Comparison")

    lines += ["### Control points", "",
              f"v0.0.1 ran again inside the same rounds. A point passes within {CONTROL_LIMITS[False]:.0%} of its published value with MTP off and {CONTROL_LIMITS[True]:.0%} with MTP on. "
              + ("Every point passed, so the published llama.cpp and v0.0.1 values stay comparable with the new ones." if good
                 else "The failed points all show a faster machine. The other points passed."), ""]
    names = dict(total_ns="Request time", prefill_tps="Prefill", generation_tps="Generation")
    rows = [[size(c["case_id"]), "on" if c["arm"].endswith("-mtp") else "off", VISIT_NAMES[c["visit"]], names[c["metric"]],
             number(c["published"] / (1e9 if c["metric"] == "total_ns" else 1)),
             number(c["measured"] / (1e9 if c["metric"] == "total_ns" else 1)) if c["measured"] else "—",
             percent(c["change"]), "Pass" if c["passed"] else "Fail"] for c in summary["controls"]]
    lines += table(["Input × lanes", "MTP", "Visit", "Metric", "Published", "Measured", "Change", "Result"], rows, 4)

    lines += ["## Evidence", ""]
    rows = [[TITLES[k], f"[Manifest](data/evidence/{v}/experiment.json)", f"[Ledger](data/evidence/{v}/runs.jsonl.gz)"] for k, v in STUDIES.items()]
    lines += table(["Study", "Manifest", "Ledger"], rows, 3)
    lines += ["- [Summary](data/results/summary.json) and [every value by arm and visit](data/results/cells.csv)",
              "- [Evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)",
              "- [Published v0.0.1 evidence](../omnicoder-m5-pro-v2/report.md#evidence-and-audit-tables), source of the llama.cpp and v0.0.1 values",
              "- [Method](method.md) and [reproduction commands](reproduce.md)", ""]
    return "\n".join(lines)


def changes(index, new, old):
    rows = []
    for case in SWEEP:
        times = [index.value("individual", case, arm, "total_ns") for arm in (old, new)]
        memory = [index.value("individual", case, arm, "metal_gib") for arm in (old, new)]
        rows.append([size(case).split(" ×")[0], *(number(t / 1e9 if t else None) for t in times),
                     *(percent(index.change("individual", case, new, old, m)) for m in ("total_ns", "prefill_tps", "generation_tps")),
                     number(memory[1] - memory[0]) if all(memory) else "—"])
    was, now = (index.summary["versions"][k] for k in (PAST, CANDIDATE))
    return ["First use, one request.", ""] + table(
        ["Input", f"{was} request (s)", f"{now} request (s)", "Request time", "Prefill", "Generation", "Metal memory (GiB)"], rows)


# README ---------------------------------------------------------------------

def front(root, where="benchmarks/results/omnicoder-m5-pro-v3"):
    """The Performance section of the repository README, from its heading to the next one."""
    summary = read(root / "data/results/summary.json")
    index = Index(summary)
    now, was = (summary["versions"][k] for k in (CANDIDATE, PAST))
    rev = {k: summary["revisions"][k] for k in (STOCK, CANDIDATE)}
    rep = f"{where}/report.md"

    def seconds(arm, case=SWEEP[0]):
        return number(index.value("individual", case, arm, "total_ns") / 1e9, 3)

    def figure(output, alt, tag, section):
        base = f"{where}/data/results/figures/first/{output}"
        return [f"![{alt}]({base}.png)", "", f"{tag} · [CSV]({base}.csv) · [Report]({rep}#{section}) · [Full size]({base}.png)", ""]

    served = f"A default LWIE load, which chooses its draft depth, took {seconds(SERVED)} s. "
    eight = [index.value("scale", "code-10000-1024-x8", a + "-mtp", "generation_tps") for a in (STOCK, CANDIDATE)]
    lines = ["## Performance", "",
             f"[Try a local model](#try-a-local-model) · [Full {now} report]({rep}) · [Data and reproduction](#benchmark-data-and-reproduction)", "",
             f"**OmniCoder-9B Q8_0 on Apple M5 Pro, 24 GiB.** With multi-token prediction (MTP) enabled in both engines, a 10K coding request took **{seconds(CANDIDATE + '-mtp')} s in LWIE** and **{seconds(STOCK + '-mtp')} s in llama.cpp** from prompt processing through response completion. {served}With MTP and [eight concurrent 10K requests]({rep}#scalability), LWIE generated {number(eight[1])} tokens/s in total and llama.cpp {number(eight[0])}.", "",
             f"The charts compare [LWIE {now} at {rev[CANDIDATE][:8]}](https://github.com/ddonofrio/lwie/commit/{rev[CANDIDATE]}) and [stock llama.cpp at {rev[STOCK][:8]}](https://github.com/ggml-org/llama.cpp/commit/{rev[STOCK]}) on the first request after loading. Each run used one sequence with 131,072 positions, a 10K–110K coding prompt and 1,024 greedy output tokens. Here, 1K means 1,000 formatted input tokens. LWIE points show the midpoint of {ROUNDS} rounds. The llama.cpp values were measured on {summary['published_dates'][0]}, with eight rounds at 10K and 20K and one at each longer prompt. " + (f"[Control runs]({rep}#control-points) confirmed that the machine still reproduces that day's results."
                if summary["machine_unchanged"] else f"[Control runs]({rep}#control-points) found a difference. " + shift(summary, "readme")), ""]
    notes = {
        "prefill_tps": "Prefill measures how many input tokens the engine processes per second. The timer ends at synchronized logits in llama.cpp and at fused greedy selection in LWIE.",
        "generation_tps": "Generation starts at the first output token. Each response contributes 1,023 intervals between tokens.",
        "speedup": f"Both charts use **stock llama.cpp with MTP off as 1×** at each prompt length. Divide that reference time by each engine's full request time. At 110K with MTP on, LWIE took {seconds(CANDIDATE + '-mtp', SWEEP[-1])} s and llama.cpp took {seconds(STOCK + '-mtp', SWEEP[-1])} s.",
    }
    moved = {c["metric"] for c in summary["controls"] if not c["passed"]}
    source = {"prefill_tps": "prefill_tps", "speedup": "total_ns", "generation_tps": "generation_tps"}
    for title, stem, metric, section in FRONT:
        lines += [f"### {title}", "", notes[metric], ""]
        if source[metric] in moved:
            most = max((c["change"] for c in summary["controls"] if c["metric"] == source[metric]), key=abs)
            effect = f"prompts up to {most:.1%} faster" if most > 0 else f"requests in up to {-most:.1%} less time"
            lines += [f"**The two engines ran on different days.** In the [control runs]({rep}#control-points), the machine "
                      f"processed {effect} than on the day of the llama.cpp values. Part of LWIE's lead here may come from that.", ""]
        for name in ("off", "on"):
            output = f"{stem}-mtp-{name}"
            _, chosen, _ = largest(points(root, "first", output))
            alt = f"{title} with MTP {name}. At 110K, " + " and ".join(
                f"{r['label'].split(' · ')[0]} reached {quantity(r)}" for r in chosen) + "."
            lines += figure(output, alt, f"MTP {name}", section)
    a, b = (same_change(summary, c, "total_ns") for c in CONTROLS["individual"])
    lines += [f"### Progress since v{was}", "",
              f"Both versions run as an application loads them, without options. v{was} did not draft tokens by default, and {now} does when it finds a prediction head. In the same rounds, the full request time changed by {percent(a)} at 10K and {percent(b)} at 100K. [Same rounds]({rep}#same-rounds) · [Every length and setting]({rep}#compared-with-v001)", "",
              f"The charts take v{was} from its published study. The machine changed since then, so part of the gain in requests per hour may come from that.", ""]
    for key, tag in (("generation", "Generation"), ("request", "Completed requests per hour")):
        output = f"compare-default-{key}"
        _, chosen, _ = largest(points(root, "first", output))
        alt = f"{tag} of each version. At 110K, " + " and ".join(
            f"{r['label'].split(' · ')[0]} reached {quantity(r)}" for r in chosen) + "."
        lines += figure(output, alt, tag, "compared-with-v001")
    lines += ["### Benchmark data and reproduction", "",
              f"The [{now} report]({rep}) covers first use and reset, [two 50K requests]({rep}#single-vs-parallel), [parallel prefill]({rep}#parallel-prefill), [requests per hour]({rep}#end-to-end-throughput), [scaling]({rep}#scalability), [memory efficiency]({rep}#memory-efficiency), [MTP acceptance]({rep}#mtp-acceptance), [output parity]({rep}#output-parity) and the [comparison with v{was}]({rep}#compared-with-v001). The [v{was} report](benchmarks/results/omnicoder-m5-pro-v2/report.md) holds the source of the llama.cpp values.", "",
              f"[Measurement method]({where}/method.md) · [Offline reproduction]({where}/reproduce.md#rebuild-the-figures-offline) · [Evidence and checksums]({rep}#evidence)", "",
              "<details>", "<summary>Source runs and evidence archives</summary>", ""]
    old = "benchmarks/results/omnicoder-m5-pro-v2"
    rows = [[TITLES[k], f"[Manifest]({where}/data/evidence/{v}/experiment.json)", f"[JSONL]({where}/data/evidence/{v}/runs.jsonl.gz)",
             f"[Summary]({where}/data/results/summary.json)"] for k, v in STUDIES.items()]
    lines += table(["Study", "Settings", "Runs (gzip)", "Results"], rows, 4)
    lines += [f"- LWIE {now} · [Archive index]({where}/data/evidence/volumes.json) · [Checksums]({where}/data/SHA256SUMS)",
              f"- llama.cpp and LWIE {was} · [Single requests]({old}/data/SHA256SUMS) · [Parallel requests]({old}/parallel-data/SHA256SUMS)", "",
              "</details>", ""]
    return "\n".join(lines)


def replace_section(text, section):
    start, end = "## Performance\n", "\n## Try a local model\n"
    require(text.count(start) == text.count(end) == 1, "README section limits")
    a, b = text.index(start), text.index(end)
    return text[:a] + section + text[b:]



if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for name, help_text in (("package", "WORK RELEASE"), ("reproduce", "RELEASE OUTPUT"), ("report", "SERIES REPORT.md"),
                            ("readme", "SERIES README.md")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("source", type=Path)
        p.add_argument("target", type=Path)
    args = cli.parse_args()
    if args.action == "package":
        package(args.source, args.target)
    elif args.action == "reproduce":
        reproduce(args.source, args.target)
    elif args.action == "report":
        args.target.write_text(report(args.source), encoding="utf-8")
    else:
        args.target.write_text(replace_section(args.target.read_text(encoding="utf-8"), front(args.source)), encoding="utf-8")

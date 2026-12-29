"""Package the evidence, reproduce it offline and write the report and the README section."""

import argparse
import csv
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from study import CANDIDATE, ID, ISSUE, ROUNDS, SERVED, STOCK, STUDIES, VISITS, Study
from analyze import Index, drafting, generate, label, named, panels
from archive import pack, review, unpack
from release import checksums, compare, compress_records, restore_records
from tools.metrics import require
from tools.validate import HOME, read, validate, write

VISIT_NAMES = {"first": "First request", "reset": "Second request, without a pause"}
SWEEP = [f"code-{n}-1024-x1" for n in range(10_000, 110_001, 10_000)]
TITLES = dict(individual="Single request", served="Single request · ordinary load",
              pair="50K · 1 or 2 requests", scale="10K · 1 to 8 requests")
PAIR_CASE, SCALE_CASE = "code-50000-1024-x2", "code-10000-1024-x8"
FIGURES = {
    1: ("Single-request generation", ""),
    2: ("Single vs. parallel", "Two 50K requests at once."),
    3: ("Full-request speedup", "1× is llama.cpp with MTP off."),
    4: ("Single-request prefill", ""),
    5: ("Parallel prefill", ""),
    6: ("End-to-end throughput", ""),
    7: ("Scalability", ""),
    10: ("MTP acceptance", "At most four drafts per verification. The two conversations part at token 770, so both count up to there."),
}
SERVICE = "Several requests at once run in the benchmark driver, and with MTP on through the joint loop of LWIE, changed only to hand over the tokens of each pass. The LWIE service still answers one request at a time."
DRAFTING = "With MTP on, every LWIE point here uses adaptive drafts, the policy of its ordinary load: from the head and from repeated text. Its value at one request therefore differs from the single-request charts, which use four drafts. llama.cpp uses four per request, the only depth measured."
FRONT = (("Prefill speed", "04-single-request-prefill", "prefill_tps", "single-request-prefill"),
         ("Generation speed", "01-single-request-generation", "generation_tps", "single-request-generation"),
         ("Full-request speedup", "03-full-request-speedup", "speedup", "full-request-speedup"))
UNCHANGED = "The Qwen3.5 engine and the SDK have the same code from this LWIE revision to 0.46.1-alpha, apart from the version number."
# The commit time of the revision whose build record leaves it out.
COMMITTED = {"006c8ea0858c443240ec6eb2ac01c260d9c38b89": "2026-12-26T15:39:13Z"}
METRIC_NAMES = dict(total_ns="Request time", prefill_tps="Prefill", generation_tps="Generation")


# Evidence -------------------------------------------------------------------

LOOSE = ("admission.jsonl", "builds.json", "revisions.json", "pilot.json", "complete.json",
         "current-instrument.sha256", "conditions.json")


# What other programs did on the Mac before a process. Their names stay on the Mac.
PRIVATE = ("busiest", "disturbing", "engines")


def without_programs(state):
    return {k: v for k, v in state.items() if k not in PRIVATE}


def staged(work, members, folder):
    """A copy of the evidence without the names of the programs that ran beside the study."""
    for path in members:
        target = folder / path.relative_to(work)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "judged.json":
            state = read(path)
            write(target, dict(state, start=without_programs(state["start"])))
        elif path.name.endswith(".before.json"):
            write(target, without_programs(read(path)))
        else:
            shutil.copyfile(path, target)
    return [folder / path.relative_to(work) for path in members]


def package(work, release):
    require(not release.exists(), "Fresh output directory")
    for study, facts in read(work / "complete.json")["studies"].items():
        b = Study(work / "experiments" / STUDIES[study])
        require(b.sha == facts["manifest"] and len(validate(b)) == facts["visits"], "Completed study")
    evidence = release / "evidence"
    members = [work / name for name in LOOSE]
    members += [p for p in (work / "pilot").rglob("*") if p.is_file()]
    members += [p for p in (work / "conditions").rglob("*") if p.is_file()]
    for name in STUDIES.values():
        folder, public = work / "experiments" / name, evidence / name
        public.mkdir(parents=True)
        review(folder / "experiment.json")
        shutil.copyfile(folder / "experiment.json", public / "experiment.json")
        compress_records(folder / "runs.jsonl", public / "runs.jsonl.gz")
        members += [folder / p for p in ("manifest.sha256", "figures-v1.json", "decisions.jsonl") if (folder / p).exists()]
        members += [p for part in ("evidence", "inputs") for p in (folder / part).rglob("*") if p.is_file()]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        pack(folder, evidence, staged(work, members, folder))
    write(evidence / "release.json", dict(version=1, study=ID, experiments=list(STUDIES.values())))
    generate({k: Study(work / "experiments" / v) for k, v in STUDIES.items()}, release / "results")
    (release / "SHA256SUMS").write_text(checksums(release))


def joint_records(work, series="joint"):
    """Each joint process with its build and the GPU temperature that it started from."""
    built = read(work / f"{series}-build.json")
    build = dict(revision=built["commit"], build_sha256=built["binary"])
    if utc := built.get("revision_utc") or COMMITTED.get(built["commit"]):
        build["revision_utc"] = utc
    return [dict(read(p), start_c=read(work / f"conditions/{series}/{p.parent.name}.before.json")["gpu_c"], series=series,
                 build=None if read(p)["arm"].startswith(STOCK) else build)
            for p in sorted((work / series).glob("*/record.json"))]


def restored(evidence, tmp):
    """The bundles, the joint passes, the memory records and the later revision of a published release."""
    work = Path(tmp) / "work"
    unpack(evidence, work)
    for name in STUDIES.values():
        folder = work / "experiments" / name
        shutil.copyfile(evidence / name / "experiment.json", folder / "experiment.json")
        restore_records(evidence / name / "runs.jsonl.gz", folder / "runs.jsonl")
    joint = []
    if (evidence / "joint").is_dir():
        unpack(evidence / "joint", Path(tmp) / "passes")
        joint = joint_records(Path(tmp) / "passes")
    memory = []
    if (evidence / "memory").is_dir():
        unpack(evidence / "memory", Path(tmp) / "held")
        memory = [read(p) for p in sorted((Path(tmp) / "held/memory").glob("*/record.json"))]
    later = []
    if (evidence / "again").is_dir():
        unpack(evidence / "again", Path(tmp) / "later")
        later = joint_records(Path(tmp) / "later", "again")
    return {k: Study(work / "experiments" / v) for k, v in STUDIES.items()}, joint, memory, later


def refresh(release, joint=None, memory=None, again=None):
    """Generate the results again, with exported joint passes or memory records in place of earlier ones."""
    for name, exported in (("joint", joint), ("memory", memory), ("again", again)):
        if exported:
            shutil.rmtree(release / "evidence" / name, ignore_errors=True)
            shutil.copytree(exported, release / "evidence" / name)
    shutil.rmtree(release / "results")
    with tempfile.TemporaryDirectory() as tmp:
        bundles, *extra = restored(release / "evidence", tmp)
        generate(bundles, release / "results", *extra)
    (release / "SHA256SUMS").write_text(checksums(release))


def reproduce(release, destination):
    require((release / "SHA256SUMS").read_text() == checksums(release), "Release checksums")
    evidence = release / "evidence"
    require(read(evidence / "release.json") == dict(version=1, study=ID, experiments=list(STUDIES.values())),
            "Supported release")
    with tempfile.TemporaryDirectory() as tmp:
        bundles, *extra = restored(evidence, tmp)
        generate(bundles, destination, *extra)
    compare(release / "results", destination)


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
    mode = f"MTP {spec['mode']}" if spec["mode"] else heading
    out = [f"**{mode}** · [CSV]({base}.csv) · [Coverage]({base}.missing.json) · [SVG]({base}.svg)", "",
           f"![{heading} · {VISIT_NAMES[visit]} · {mode}]({base}.png)", ""]
    return out


def folded(root, specs, heading):
    out = []
    for visit in VISITS:
        out += ["<details open>" if visit == "first" else "<details>", f"<summary>{VISIT_NAMES[visit]}</summary>", ""]
        for spec in specs:
            out += panel(root, visit, spec, heading)
        out += ["</details>", ""]
    return out


def acceptance(summary):
    """Draft counts of both engines, each read by its name."""
    columns = {"Verifications": "verification_steps", "Proposed": "draft_tokens_proposed",
               "Accepted": "draft_tokens_accepted", "Rejected": "draft_tokens_rejected",
               "Corrections": "fallback_tokens", "Bonuses": "bonus_tokens"}
    rows = []
    for r in summary["results"]:
        if r["drafts"] and r["study"] == "individual" and "-10000-" in r["case_id"]:
            d = r["drafts"]
            proposed, accepted = d["draft_tokens_proposed"], d["draft_tokens_accepted"]
            require(proposed == accepted + d["draft_tokens_rejected"], "Draft balance")
            rows.append([size(r["case_id"]), label(summary, r["arm"]), VISIT_NAMES[r["visit"]], str(len(r["runs"])),
                         *(f"{d[field]:,}" for field in columns.values()), f"{accepted / proposed:.1%}"])
    return table(["Input", "Arm", "Visit", "Rounds", *columns, "Accepted / proposed"], rows, 3)


def memory_section(summary):
    lines = ["## Memory", ""]
    held = summary["memory"]
    if not held:
        return lines + ["Still to be measured in the same way for both engines.", ""]
    lines += ["The memory of the Mac that is wired while an engine generates, above what was wired before its process. Each value is the midpoint of its rounds, and the brackets hold both.", "",
              "![Memory while generating](data/results/figures/memory.png)", ""]
    rows = [[f"{r['input_tokens']:,}", label(summary, r["arm"]),
             *(spread(r["visits"][v][k], 2**30) for v in VISITS for k in ("lowest", "peak"))] for r in held]
    return lines + table(["Input", "Arm", "First request, lowest (GiB)", "Peak (GiB)", "Second request, lowest (GiB)", "Peak (GiB)"], rows, 2)


def widest(summary, metric):
    """The point whose two rounds lie furthest apart on the first request."""
    found = [r for r in summary["repeatability"] if r["metric"] == metric and r["visit"] == "first"]
    return max(found, key=lambda r: r["spread"])


def later(summary):
    """The rows that a later LWIE revision measured, on the first request."""
    return [r for r in summary["results"] if r.get("version") and r["visit"] == "first"]


def later_section(index):
    """What the later revision replaced, and how llama.cpp repeated beside it."""
    summary = index.summary
    rows = []
    for old in summary["replaced"]:
        new = index.row(old["study"], old["case_id"], old["arm"], old["visit"])
        rows.append([size(old["case_id"]), VISIT_NAMES[old["visit"]], label(summary, old["arm"]), named(summary, new),
                     *(" / ".join(number(r["stats"][m]["median"] / scale) for r in (old, new)) for m, scale in (("total_ns", 1e9), ("generation_tps", 1)))])
    if not rows:
        return []
    one = later(summary)[0]
    dates = " and ".join(sorted({r["date"] for r in later(summary)}))
    apart = max(abs(c[m]["later"]["median"] / c[m]["published"]["median"] - 1) for c in summary["later_control"] for m in ("total_ns", "generation_tps"))
    lead = index.change("scale", SCALE_CASE, CANDIDATE, STOCK, "generation_tps")
    limit = widest(summary, "total_ns")["spread"]
    level = f"With eight requests and MTP off, its generation is level with llama.cpp: the difference is {lead:+.1%}, and rounds of this study lie up to {limit:.1%} apart." if round(lead, 3) <= round(limit, 3) else ""
    return ["## Several requests, measured again", "",
            f"LWIE {one['version']} at [`{one['commit'][:8]}`](https://github.com/ddonofrio/lwie/commit/{one['commit']}) gives the points of one to eight requests of 10K. It ran on {dates}, two processes for each point, and every output matched the stock reference. One llama.cpp process for each MTP setting ran on each day, within {apart:.1%} of its published values. The later program does not measure memory or the interval between the first two tokens, so `cells.csv` leaves them empty for these points. This table keeps the values that they replace. Every other LWIE point comes from {summary['versions'][CANDIDATE]}. {level}", "",
            *table(["Input × lanes", "Visit", "Before", "Now", "Request, before / now (s)", "Generation, before / now (tokens/s)"], rows, 4)]


def comparison(index, suffix):
    rows = []
    texts = [("individual", "prose-10000-1024-x1")] if suffix else []
    for study, case in ([("individual", c) for c in SWEEP] + texts + [("pair", f"code-50000-1024-x{n}") for n in (1, 2)]
                        + [("scale", f"code-10000-1024-x{n}") for n in (1, 2, 4, 8)]):
        times = [index.value(study, case, arm + suffix, "total_ns") for arm in (STOCK, CANDIDATE)]
        few = min((index.row(study, case, arm + suffix) or {}).get("stats", {}).get("total_ns", {}).get("n", ROUNDS) for arm in (STOCK, CANDIDATE))
        rows.append([TITLES[study], size(case) + ("" if few == ROUNDS else f" (LWIE: {few} round)")
                     + (f" (LWIE {again['version']})" if (again := index.row(study, case, CANDIDATE + suffix) or {}).get("version") else ""), *(number(t / 1e9 if t else None) for t in times),
                     *(percent(index.change(study, case, CANDIDATE + suffix, STOCK + suffix, m))
                       for m in ("total_ns", "prefill_tps", "generation_tps"))])
    return table(["Study", "Input × lanes", "llama.cpp (s)", "LWIE (s)", "Request time", "Prefill", "Generation"], rows, 2)


def report(root):
    summary = read(root / "data/results/summary.json")
    index = Index(summary)
    head = read(root / f"data/evidence/{ID}/experiment.json")
    now = summary["versions"][CANDIDATE]
    dates = " to ".join(dict.fromkeys(summary["dates"][:1] + summary["dates"][-1:]))
    lines = [f"# LWIE {now} benchmark report", ""]
    if summary["synthetic"]:
        lines += ["**Rehearsal on synthetic values. No number here is a measurement.**", ""]
    lines += [
        f"**OmniCoder-9B Q8_0 on Apple M5 Pro.** This report compares LWIE {now} with stock llama.cpp. Both engines ran side by side in every case, from the same [starting condition](method.md#starting-condition). It covers loaded, greedy requests through the public Rust SDK, with 1,024 output tokens per lane. Generated IDs and decoded bytes are checked against the stock llama.cpp reference.",
        "", f"[Method](method.md) · [Reproduction](reproduce.md) · [Evidence](#evidence) · [Issue #{ISSUE.rsplit('/', 1)[1]}]({ISSUE})", ""]
    lines += ["## Scope", "",
              f"The test host was a {head['hardware']['device']} with a 15-core Apple M5 Pro CPU, a 16-core GPU, 24 GiB of unified memory and {head['environment']['os']}. It ran in High Power mode with its fan at the maximum. LWIE used {head['engines'][CANDIDATE]['compiler']}. Results apply to these frozen inputs, capacities, builds and settings. {UNCHANGED}", ""]
    rows = [[label(summary, arm), f"`{summary['revisions'][arm][:8]}`", dates, str(ROUNDS)] for arm in (STOCK, CANDIDATE)]
    rows += [[f"LWIE {version}, one to eight requests of 10K", f"`{commit[:8]}`", date, str(ROUNDS)]
             for version, commit, date in sorted({(r["version"], r["commit"], r["date"]) for r in later(summary)})]
    lines += table(["Engine", "Revision", "Date (UTC)", "Rounds"], rows, 3)
    counts = [[TITLES[k], f"`{v['experiment_id']}`", str(v["visits"]), str(v["excluded"]), str(v["statuses"].get("mismatch", 0))]
              for k, v in summary["studies"].items()]
    lines += table(["Study", "Experiment", "Visits", "Excluded", "Divergent"], counts, 2)
    lines += ["Each value is the midpoint of two rounds, unless its row or chart says otherwise.", "",
              "## Side by side", ""]
    for suffix, name in (("", "off"), ("-mtp", "on")):
        lines += [f"**MTP {name}, first request.** Request time favours LWIE when the change is negative, and the rates when it is positive.", ""]
        lines += comparison(index, suffix)
        if suffix:
            lines += [f"The rows named single request use four drafts in both engines. In the rows with 1 to 8 requests LWIE uses adaptive drafts, the policy of its ordinary load, and llama.cpp four per request, the only depth measured. Those LWIE rows come from later sessions, tied to these values by llama.cpp processes that ran beside them, within 0.7%. The 10K conversation is left out, because the two texts [part at token 770](#output-parity).", ""]
    lines += later_section(index)
    lines += ["## Repeatability", "",
              "The distance between the two rounds of each point, on the first request. Read a difference between the engines that is smaller than the largest distance of its metric as level.", ""]
    rows = []
    for metric, name in METRIC_NAMES.items():
        spreads = sorted(r["spread"] for r in summary["repeatability"] if r["metric"] == metric and r["visit"] == "first")
        top = widest(summary, metric)
        rows.append([name, str(len(spreads)), f"{spreads[len(spreads) // 2]:.1%}", f"{top['spread']:.1%}",
                     f"{label(summary, top['arm'])}, {size(top['case_id'])}"])
    lines += table(["Metric", "Points", "Median", "Largest", "Largest at"], rows)
    lines += ["## The machine", "",
              "Lowest and highest value over the accepted processes. The joint rows are the later session of several requests with MTP on, and the rows named again are the requests of the later revision.", ""]
    lines += table(["Engine", "Request", "Requests", "GPU at the start (°C)", "GPU clock (MHz)", "Covered by the clock", "Hottest GPU (°C)", "Slowest fan (rpm)"],
                   [[r["engine"], VISIT_NAMES[r["visit"]], str(r["requests"]),
                     *(" to ".join(form(v) for v in r[name]) for name, form in (
                         ("start_c", "{:.0f}".format), ("mhz", "{:,.0f}".format), ("clock_share", "{:.0%}".format),
                         ("gpu_c_max", "{:.0f}".format), ("rpm_min", "{:,.0f}".format)))] for r in summary["machine"]], 2)
    lines += ["## Excluded requests", ""]
    if summary["excluded"]:
        lines += ["A process that breaks a rule leaves the results with both of its requests, and its case runs again. An engine that heats the GPU more would break the rule more often, so this table counts each engine and shows the values that were left out beside the ones that count.", ""]
        tally = Counter((r["arm"], r["rule"]) for r in summary["excluded"] if r["visit"] == "first")
        lines += table(["Arm", "Rule", "Processes"], [[label(summary, arm), rule, str(n)] for (arm, rule), n in sorted(tally.items())], 2)
        rows = []
        for r in summary["excluded"]:
            study = "individual" if r["study"] == "served" else r["study"]
            pairs = []
            for metric, scale in (("total_ns", 1e9), ("prefill_tps", 1), ("generation_tps", 1)):
                kept = index.value(study, r["case_id"], r["arm"], metric, r["visit"])
                pairs.append(" / ".join(number(v / scale) if v else "none" for v in (r["values"].get(metric), kept)))
            rows.append([size(r["case_id"]), label(summary, r["arm"]), VISIT_NAMES[r["visit"]], (r["reason"] or r["rule"]).replace("|", "/"), *pairs])
        lines += table(["Input × lanes", "Arm", "Request", "Reason", "Request time, out / kept (s)", "Prefill, out / kept (tokens/s)", "Generation, out / kept (tokens/s)"], rows, 4)
    else:
        lines += ["No process of the main schedule broke a rule.", ""]
    if summary["joint_refused"]:
        lines += ["These joint processes broke a rule, left the results with both of their requests and ran again. Counting them would change no comparison.", ""]
        lines += table(["Input × lanes", "Arm", "Round", "Request", "Reason", "Request time (s)", "Generation (tokens/s)"],
                       [[size(r["case_id"]), label(summary, r["arm"]), str(r["round"]), VISIT_NAMES[r["visit"]],
                         "; ".join(r["reasons"]) or "none in this request", number(r["values"]["total_ns"] / 1e9),
                         number(r["values"]["generation_tps"])] for r in summary["joint_refused"]], 5)
    lines += ["## Observed timings", ""]
    rows = []
    for study, case in (("individual", SWEEP[0]), ("individual", SWEEP[9]), ("pair", PAIR_CASE), ("scale", SCALE_CASE)):
        for visit in VISITS:
            for arm in (STOCK, CANDIDATE, STOCK + "-mtp", CANDIDATE + "-mtp", SERVED):
                row = index.row(study, case, arm, visit)
                if row and row["stats"]:
                    rows.append([size(case), VISIT_NAMES[visit], named(summary, row) + drafting(row), str(len(row["runs"])),
                                 *(spread(row["stats"].get(m), 1e9, 3) for m in ("total_ns", "ttft_ns", "generation_ns"))])
    lines += table(["Input × lanes", "Visit", "Arm", "Rounds", "Request (s)", "First token (s)", "Generation (s)"], rows, 3)

    diverged = [r for r in summary["results"] if r["diagnostic"]]
    lines += ["## Output parity", ""]
    if diverged:
        lines += ["These outputs differ from the stock reference. Their timings stay out of the charts ([PARITY-01](../../../.agents/investigations/parity-01.md)).", ""]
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
        lines += [f"## {title}", ""] + ([text, ""] if text else [])
        if n in (2, 7):
            lines += [f"{SERVICE} {DRAFTING}", ""]
        lines += folded(root, [s for s in specs if s["number"] == n], title)
        if n == 10:
            lines += acceptance(summary)
    lines += ["## Ordinary load", "", "LWIE as an application loads it, without options. llama.cpp with MTP proposes four drafts.", ""]
    rows = []
    for case in SWEEP:
        values = [index.value("individual", case, arm, "total_ns") for arm in (STOCK, STOCK + "-mtp", SERVED)]
        rows.append([size(case).split(" ×")[0], *(number(v / 1e9 if v else None) for v in values),
                     *(number(index.value("individual", case, arm, "generation_tps")) for arm in (STOCK + "-mtp", SERVED))])
    lines += table(["Input", "llama.cpp (s)", "llama.cpp · MTP (s)", "LWIE ordinary load (s)", "llama.cpp · MTP (tokens/s)", "LWIE ordinary load (tokens/s)"], rows)
    lines += folded(root, [s for s in specs if s["output"].startswith("default-")], "Ordinary load")
    lines += memory_section(summary)

    lines += ["## Evidence", ""]
    rows = [[TITLES[k], f"[Manifest](data/evidence/{v}/experiment.json)", f"[Ledger](data/evidence/{v}/runs.jsonl.gz)"] for k, v in STUDIES.items()]
    lines += table(["Study", "Manifest", "Ledger"], rows, 3)
    lines += ["- [Summary](data/results/summary.json) and [every value by arm and visit](data/results/cells.csv)",
              "- [Evidence volumes](data/evidence/volumes.json), with the state of the machine around each process, and [checksums](data/SHA256SUMS)",
              "- [Method](method.md) and [reproduction commands](reproduce.md)", ""]
    return "\n".join(charts_first(lines))


def charts_first(lines):
    """Open with the charts. The tables about the runs follow."""
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")] + [len(lines)]
    sections = [lines[a:b] for a, b in zip(starts, starts[1:])]
    late = ("Side by side", "Several requests, measured again", "Scope", "Observed timings", "Output parity", "Repeatability", "The machine", "Excluded requests", "Evidence")
    ranked = sorted(sections, key=lambda part: late.index(part[0][3:]) + 1 if part[0][3:] in late else 0)
    return lines[:starts[0]] + [line for part in ranked for line in part]


# README ---------------------------------------------------------------------

SECTION = ("### OmniCoder-9B beside llama.cpp", "### Qwen4-35B-A3B beside Splash")


def front(root, where="benchmarks/results/omnicoder-m5-pro-v4"):
    """The part of the repository README about this model, from its heading to the next one."""
    summary = read(root / "data/results/summary.json")
    index = Index(summary)
    now = summary["versions"][CANDIDATE]
    rev = {k: summary["revisions"][k] for k in (STOCK, CANDIDATE)}
    rep = f"{where}/report.md"
    dates = " to ".join(dict.fromkeys(summary["dates"][:1] + summary["dates"][-1:]))
    apart = widest(summary, "total_ns")["spread"]
    pairs = [arm + mode for mode in ("", "-mtp") for arm in (STOCK, CANDIDATE)]

    def seconds(study, case, arm):
        return number(index.value(study, case, arm, "total_ns") / 1e9)

    def rate(study, case, arm):
        return number(index.value(study, case, arm, "generation_tps"))

    def figure(base, alt, tag, section, data=True):
        base = f"{where}/data/results/figures/{base}"
        csv = f" · [CSV]({base}.csv)" if data else ""
        return [f"![{alt}]({base}.png)", "", f"{tag}{csv} · [Report]({rep}#{section})", ""]

    lines = [SECTION[0], "",
             f"**LWIE {now} and llama.cpp, side by side.** OmniCoder-9B Q8_0 on a Mac mini with Apple M5 Pro and 24 GiB · coding prompts of 10K to 110K tokens, 1,024 output tokens · first request after loading · two rounds on {dates}, [High Power mode, fan at its maximum]({where}/method.md#starting-condition)", "",
             f"[Full report]({rep}) · [Method]({where}/method.md) · [Reproduction]({where}/reproduce.md) · [LWIE {rev[CANDIDATE][:8]}](https://github.com/ddonofrio/lwie/commit/{rev[CANDIDATE]}) · [llama.cpp {rev[STOCK][:8]}](https://github.com/ggml-org/llama.cpp/commit/{rev[STOCK]})", "",
             "**One request, seconds to complete.** MTP is multi-token prediction with four drafts. The default load of LWIE chooses its draft depth.", ""]
    lines += table(["Prompt", "llama.cpp", "LWIE", "llama.cpp · MTP", "LWIE · MTP", "LWIE · default load"],
                   [[size(case).split(" ×")[0], *(seconds("individual", case, arm) for arm in (*pairs, SERVED))]
                    for case in (SWEEP[0], SWEEP[4], SWEEP[-1])])
    lines += ["**Several 10K requests at once**, in the benchmark driver. With MTP, LWIE chooses its draft depth here and llama.cpp uses four drafts, the only depth measured. The LWIE service answers one request at a time.", ""]
    cases = [f"code-10000-1024-x{n}" for n in (2, 4, 8)]
    lines += table(["Requests", *(f"{'LWIE' if arm.startswith(CANDIDATE) else 'llama.cpp'}{' · MTP' if arm.endswith('-mtp') else ''}" for arm in pairs)],
                   [[f"{case.rsplit('x', 1)[1]} · {name}", *(show("scale", case, arm) for arm in pairs)]
                    for name, show in (("all complete (s)", seconds), ("generation (tokens/s)", rate)) for case in cases])
    one = later(summary)[0]
    again = " and ".join(sorted({r["date"] for r in later(summary)}))
    prose = [rate("individual", "prose-10000-1024-x1", arm + "-mtp") for arm in (STOCK, CANDIDATE)]
    lines += [f"LWIE {one['version']} gives the rows of several requests, measured on {again}, and {now} the others. llama.cpp generates faster on [prose with MTP]({rep}#side-by-side): {prose[0]} against {prose[1]} tokens/s. The coding prompt accepts nearly every draft. Rounds differ by up to {apart:.1%}, so read a smaller difference, such as the generation of four requests with MTP or of eight without it, as level.", ""]
    for title, stem, metric, section in FRONT:
        lines += [f"#### {title}", ""] + (["Stock llama.cpp with MTP off is 1× at each prompt length.", ""] if metric == "speedup" else [])
        for name in ("off", "on"):
            output = f"{stem}-mtp-{name}"
            _, chosen, _ = largest(points(root, "first", output))
            alt = f"{title} with MTP {name}. At 110K, " + " and ".join(
                f"{r['label'].split(' · ')[0]} reached {quantity(r)}" for r in chosen) + "."
            lines += figure(f"first/{output}", alt, f"MTP {name}", section)
    lines += ["#### Several requests at once", ""]
    for name, mode in (("off", ""), ("on", "-mtp")):
        ends = " and ".join(f"{who} {rate('scale', SCALE_CASE, arm + mode)}" for who, arm in (("LWIE", CANDIDATE), ("llama.cpp", STOCK)))
        lines += figure(f"first/07-scalability-mtp-{name}", f"Total generation of one to eight 10K requests with MTP {name}. With eight, {ends} tokens/s.", f"MTP {name}", "scalability")
    held = {n: {r["arm"]: r["visits"]["first"]["lowest"]["median"] / 2**30 for r in summary["memory"] if r["input_tokens"] == n} for n in (10_000, 50_000)}
    more = [arms[CANDIDATE + mode] - arms[STOCK + mode] for arms in held.values() for mode in ("", "-mtp")]
    lines += ["#### Memory", "",
              f"LWIE holds {min(more):.1f} to {max(more):.1f} GiB more wired memory while one request generates. It keeps the token table there, and llama.cpp reads it from the file, outside this measure.", ""]
    ends = " and ".join(f"{who} {held[10_000][arm]:.2f}" for who, arm in (("LWIE", CANDIDATE), ("llama.cpp", STOCK)))
    lines += figure("memory", f"Memory while generating. At 10K with MTP off, {ends} GiB.", "One request", "memory", data=False)
    return "\n".join(lines)


def replace_section(text, section):
    start, end = f"\n{SECTION[0]}\n", f"\n{SECTION[1]}\n"
    require(text.count(start) == text.count(end) == 1, "README section limits")
    a, b = text.index(start) + 1, text.index(end)
    return text[:a] + section + text[b:]



if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for name, help_text in (("package", "WORK RELEASE"), ("reproduce", "RELEASE OUTPUT"), ("report", "SERIES REPORT.md"),
                            ("readme", "SERIES README.md")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("source", type=Path)
        p.add_argument("target", type=Path)
    p = sub.add_parser("refresh", help="RELEASE [--joint EVIDENCE] [--memory EVIDENCE]")
    p.add_argument("source", type=Path)
    p.add_argument("--joint", type=Path)
    p.add_argument("--again", type=Path)
    p.add_argument("--memory", type=Path)
    args = cli.parse_args()
    if args.action == "package":
        package(args.source, args.target)
    elif args.action == "reproduce":
        reproduce(args.source, args.target)
    elif args.action == "refresh":
        refresh(args.source, args.joint, args.memory, args.again)
    elif args.action == "report":
        args.target.write_text(report(args.source), encoding="utf-8")
    else:
        require((args.source / "report.md").is_file(), "The report that this section links to")
        args.target.write_text(replace_section(args.target.read_text(encoding="utf-8"), front(args.source)), encoding="utf-8")

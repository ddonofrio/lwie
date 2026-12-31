"""Turn the records of the processes into values. The Mac and the offline check use the same functions."""

import csv
from statistics import median

from cases import CASES, DEFAULT, FOUND, LWIE, LWIE_MTP, ROUNDS, STOCK, STOCK_MTP, rounds, schedule
from tools import steady
from tools.metrics import require
from tools.validate import digest, lines, read, write

VISITS = ("first", "second")
TIMES = ("total_ns", "ttft_ns", "generation_ns", "generation_tps", "prefill_ns", "prefill_tps", "requests_hour")
MEMORY = ("prompt_peak", "reply_held", "reply_peak")
FOUR, ADAPTIVE = "MTP, 4 drafts", "adaptive MTP"
NAMES = {STOCK: "llama.cpp", STOCK_MTP: f"llama.cpp · {FOUR}", LWIE: "LWIE", LWIE_MTP: f"LWIE · {FOUR}", DEFAULT: f"LWIE · {ADAPTIVE}"}
ACCEPTED = "accepted_per_verification"


def uses_adaptive(arm, single):
    """Whether LWIE chooses its number of drafts: in its default load, and in the driver of several requests."""
    return arm == DEFAULT or arm == LWIE_MTP and not single


def name_of(arm, single=True):
    return NAMES[DEFAULT if uses_adaptive(arm, single) else arm]


def timings(requests):
    """The metrics of the first study: from the arrival of all requests to the end of the last one."""
    start, first = min(r["arrival_ns"] for r in requests), min(r["first_token_ns"] for r in requests)
    generation = max(r["last_token_ns"] for r in requests) - first
    total = max(r["delivery_end_ns"] for r in requests) - start
    prefill = max(r["prefill_end_ns"] for r in requests) - min(r["prefill_start_ns"] for r in requests)
    return dict(total_ns=total, ttft_ns=first - start, generation_ns=generation, prefill_ns=prefill,
                generation_tps=1e9 * sum(r["actual_output"] - 1 for r in requests) / generation,
                prefill_tps=1e9 * sum(r["actual_input"] for r in requests) / prefill,
                requests_hour=3600e9 * len(requests) / total)


def held(wired, requests):
    """Wired memory above the idle Mac while the prompts are read and while the replies are written."""
    start = min(r["arrival_ns"] for r in requests)
    first, last = (max(r[k] for r in requests) for k in ("first_token_ns", "last_token_ns"))
    inside = lambda a, b: sorted(row[1] - wired["idle"][0] for row in wired["rows"] if a <= row[0] <= b)
    prompt, reply = inside(start, first), inside(first, last)
    require(prompt and reply, "Memory samples in the prompt and in the reply")
    return dict(prompt_peak=prompt[-1], reply_held=reply[len(reply) // 2], reply_peak=reply[-1])


def parting(found, expected):
    """The first token where two replies differ, or nothing when they are equal."""
    if found == expected:
        return None
    pairs = zip(found["ids"], expected["ids"])
    return next((i for i, (a, b) in enumerate(pairs) if a != b), min(len(found["ids"]), len(expected["ids"])))


def drafts(requests, limit):
    """Verifications and drafts of the fixed depth, over the tokens before `limit`."""
    out = dict(verifications=0, proposed=0, accepted=0)
    for request in requests:
        at = 1
        for step in request.get("mtp_steps") or ():
            at += step["accepted"] + step["bonus"] + step["fallback"]
            if at > limit:
                break
            out["verifications"] += 1
            out["proposed"] += step["proposed"]
            out["accepted"] += step["accepted"]
    return out


def observe(work, folder):
    """Everything that one process says, with its verdict."""
    record = read(folder / "record.json")
    case = FOUND[record["case"]]
    source = "individual" if case.single else "pair" if case.group == "pair" else "scale"
    lanes = read(work / "lanes.json")
    paths = [lanes[f"{source}-{case.kind}-{case.tokens}-{n}"] for n in range(1, case.lanes + 1)]
    expected = [reply and read(work / reply) for _, reply in paths]
    label = f"{folder.parent.name}/{folder.name}"
    samples = list(lines(work / "conditions" / f"{label}.samples.jsonl"))
    wired = read(folder / "wired.json")
    before = read(work / "conditions" / f"{label}.before.json")
    out = dict(record, visits=[], reasons=[record["rule"]] if record["rule"] else [], start_c=before["gpu_c"],
               swapped_pages=wired["rows"][-1][2] - wired["idle"][1])
    for row in lines(folder / "stdout.jsonl"):
        requests = row["requests"]
        require([r["actual_input"] for r in requests] == [case.tokens] * case.lanes and
                all(r["actual_output"] == 1024 and not r["cache_hits"] for r in requests), "Whole prompts and replies in " + folder.name)
        if record["arm"] == DEFAULT:
            require(row["observed"]["dispatch"]["speculation"] == "adaptive", "The ordinary load finds its head")
        verdict = steady.judge(samples, [(row["batch_start_ns"], row["batch_end_ns"])])
        out["reasons"] += verdict["reasons"]
        out["visits"].append(dict(
            timings(requests), **held(wired, requests), verdict={k: verdict[k] for k in ("mhz", "clock_share", "gpu_c_max", "rpm_min") if k in verdict},
            parts_at=[want and parting(got, want) for got, want in zip(row["outputs"], expected, strict=True)],
            outputs=row["outputs"], requests=[{k: r[k] for k in ("mtp_steps", "joint") if r.get(k)} for r in requests]))
    require(len(out["visits"]) == case.visits(record["arm"]), "Requests of " + folder.name)
    out["accepted"] = not out["reasons"]
    return out


def described(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), middle=median(values), low=min(values), high=max(values))


def summarize(work):
    built = read(work / "builds.json")
    runs = [observe(work, p.parent) for p in sorted((work / "runs").glob("*/record.json"))]
    counted = {}
    for run in runs:
        if run["accepted"]:
            require(counted.setdefault((run["case"], run["arm"], run["round"]), run) is run, "One counted process for each point and round")
    require(counted.keys() == {(case.name, arm, i) for i, case, arm in schedule()}, "Every point of every round")
    rows = []
    for case in CASES:
        for arm in case.arms:
            each = [counted[case.name, arm, i] for i in range(1, rounds(arm) + 1)]
            for visit in range(case.visits(arm)):
                seen = [run["visits"][visit] for run in each]
                row = dict(case=case.name, group=case.group, kind=case.kind, tokens=case.tokens, lanes=case.lanes, arm=arm, visit=VISITS[visit],
                           stats={m: described([v[m] for v in seen]) for m in (*TIMES, *MEMORY)}, parts_at=[v["parts_at"] for v in seen])
                steps = [r["mtp_steps"] for v in seen for r in v["requests"] if r.get("mtp_steps")]
                if steps:
                    # Where the two engines write other texts, both count up to the first difference.
                    parted = [p for other in case.arms for i in range(1, rounds(other) + 1)
                              for v in counted[case.name, other, i]["visits"] for p in v["parts_at"] if p is not None and other in (STOCK_MTP, LWIE_MTP)]
                    limit = min(parted, default=1 << 30)
                    row["drafts"] = [drafts(v["requests"], limit) for v in seen]
                    row["shared_tokens"] = min(parted, default=None)
                    row["stats"][ACCEPTED] = described([d["accepted"] / d["verifications"] for d in row["drafts"]])
                rows.append(row)
    found = {(r["case"], r["arm"], r["visit"]): r for r in rows}
    for row in rows:
        base = found.get((row["case"], STOCK, row["visit"]))
        if base:
            base, own = base["stats"]["total_ns"]["middle"], row["stats"]["total_ns"]
            row["stats"]["speedup"] = dict(n=own["n"], middle=base / own["middle"], low=base / own["high"], high=base / own["low"])
    # Without a stored reply the two engines are compared with each other, request by request.
    apart = []
    for case in CASES:
        if case.group in ("prose", "long"):
            one = counted[case.name, case.arms[0], 1]["visits"][0]["outputs"]
            for arm in case.arms:
                for i in range(1, rounds(arm) + 1):
                    if (arm, i) == (case.arms[0], 1):
                        continue
                    other = counted[case.name, arm, i]["visits"][0]["outputs"]
                    apart.append(dict(case=case.name, arm=arm, round=i, parts_at=[parting(a, b) for a, b in zip(other, one)]))
    machine = {}
    for run in counted.values():
        for visit, v in enumerate(run["visits"]):
            machine.setdefault((NAMES[run["arm"]].split(" ")[0], VISITS[visit]), []).append(dict(v["verdict"], start_c=run["start_c"]))
    return dict(
        schema=1, synthetic=built.get("synthetic", False), version=built["version"], commit=built["commit"], committed=built["committed"],
        compiler=built["compiler"], system=built["system"], dates=sorted({r["at"][:10] for r in runs}), processes=len(runs), rounds=ROUNDS,
        builds_sha256=digest(work / "builds.json"), results=rows, apart=apart,
        swapped=[dict(case=r["case"], arm=r["arm"], round=r["round"], pages=r["swapped_pages"]) for r in counted.values() if r["swapped_pages"]],
        refused=[dict(case=r["case"], arm=r["arm"], round=r["round"], attempt=r["attempt"], reasons=sorted(set(r["reasons"])),
                      total_ns=r["visits"][0]["total_ns"], generation_tps=r["visits"][0]["generation_tps"]) for r in runs if not r["accepted"]],
        machine=[dict(engine=engine, visit=visit, requests=len(rows), **{
            k: [min(r[k] for r in rows if k in r), max(r[k] for r in rows if k in r)] for k in ("start_c", "mhz", "clock_share", "gpu_c_max", "rpm_min")})
            for (engine, visit), rows in sorted(machine.items())])


class Index:
    def __init__(self, summary):
        self.rows = {(r["case"], r["arm"], r["visit"]): r for r in summary["results"]}

    def stat(self, case, arm, metric, visit="first"):
        return self.rows.get((case, arm, visit), {"stats": {}})["stats"].get(metric)

    def value(self, case, arm, metric, visit="first"):
        stat = self.stat(case, arm, metric, visit)
        return stat and stat["middle"]


# Where a higher value is better, and where a lower one is.
BETTER = dict(total_ns=-1, ttft_ns=-1, prefill_tps=1, generation_tps=1, prompt_peak=-1, reply_held=-1, reply_peak=-1)


def verdicts(summary):
    """LWIE against llama.cpp at every point: ahead, behind, or level where the two ranges meet."""
    index, out = Index(summary), []
    for row in summary["results"]:
        if row["arm"].startswith(STOCK):
            continue
        rival = STOCK_MTP if row["arm"] in (LWIE_MTP, DEFAULT) else STOCK
        for metric, sign in BETTER.items():
            own, other = row["stats"][metric], index.stat(row["case"], rival, metric, row["visit"])
            if other is None:
                continue
            lead = sign * (own["middle"] / other["middle"] - 1)
            apart = own["low"] > other["high"] or own["high"] < other["low"]
            out.append(dict(case=row["case"], arm=row["arm"], visit=row["visit"], metric=metric, lwie=own["middle"], llama=other["middle"],
                            lead=lead, result="level" if not apart else "ahead" if lead > 0 else "behind"))
    return out


def cells(summary, path):
    metrics = (*TIMES, *MEMORY, "speedup", ACCEPTED)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "arm", "visit", "input_tokens", "requests", "rounds", *(f"{m}_{k}" for m in metrics for k in ("middle", "low", "high"))])
        for r in summary["results"]:
            writer.writerow([r["case"], r["arm"], r["visit"], r["tokens"], r["lanes"], r["stats"]["total_ns"]["n"],
                             *(r["stats"].get(m, {}).get(k, "") for m in metrics for k in ("middle", "low", "high"))])


def generate(work, out):
    from charts import draw

    out.mkdir(parents=True)
    summary = summarize(work)
    write(out / "summary.json", summary)
    write(out / "verdicts.json", verdicts(summary))
    cells(summary, out / "cells.csv")
    draw(summary, out / "figures")
    return summary

"""The report of a comparison of LWIE and Splash: tables, acceptance and visits.

Every figure has its number of visits, its median and its range. A difference between
the engines counts only if its 95% interval leaves zero out. The interval follows the
processes, which are the independent units, as the Splash baseline of issue #42 does.
"""
import hashlib
import json
import re
import statistics
from pathlib import Path

import numpy as np

# Student's t, two sides, 95%, for 1 to 30 degrees of freedom. More take the last, which is wider than theirs.
T = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
    2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)
SHORT = ("code", "code-new", "prose", "prose-new")
DRAWS = 10_000
UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
NAMES = {"lwie": "LWIE", "splash": "Splash"}
BETTER = {1: ("LWIE higher", "LWIE lower"), -1: ("LWIE slower", "LWIE faster")}
METRICS = {  # The field, its heading, its digits, and whether more (1) or less (-1) is better
    "tok_s": ("Tokens/s", 1, 1),
    "tokens_per_cycle": ("Tokens per cycle", 2, 1),
    "ms_per_cycle": ("ms per cycle", 2, -1),
    "ttft_s": ("First token, s", 3, -1),
    "request_s": ("Request, s", 2, -1),
}
CYCLES = "cycles.jsonl"
RUN = 12  # Words
NEW_TEXT = 0.5  # A reply is new text if fewer than this share of its runs of words came before in its request or in itself
NOT_STEADY = "the Mac was not steady: "
MARK = {True: "passes", False: "fails", None: "not decided"}


# One visit


def swap_bytes(text):
    """The used part of `vm.swapusage`."""
    found = re.search(r"used = ([\d.]+)([KMG])", text or "")
    return round(float(found[1]) * UNITS[found[2]]) if found else None


def cycles(visit, engine):
    """All cycles of a visit, also those that checked no guess."""
    if engine == "lwie":
        return visit.get("result", {}).get("speculation", {}).get("cycles")
    counts = [((visit[side].get("status") or {}).get("scheduler") or {}).get("decode_batches") for side in ("before", "after")]
    return None if None in counts else counts[1] - counts[0]


def eighth(visit):
    """Seconds from the request to the first eighth of the reply's text. The client keeps the length of every piece in both engines."""
    pieces = visit.get("emissions") or []
    goal, seen = sum(length for _, length in pieces) / 8, 0
    for at, length in pieces:
        seen += length
        if seen >= goal:
            return (at - visit["start_ns"]) / 1e9
    return None


def early_misses(visit, tokens=128):
    """Experts that were missing in the passes that made the first tokens. Only LWIE reports its passes."""
    seen = missing = 0
    for one in visit.get("result", {}).get("passes") or []:
        if seen >= tokens:
            break
        seen, missing = seen + len(one["kept"]), missing + one["missing"]
    return missing if seen >= tokens else None


def copied(visit):
    """Copied tokens that the reply kept, if LWIE reports them. Splash does not."""
    found = visit.get("result", {}).get("speculation", {}).get("copied")
    return sum(found) if isinstance(found, list) else found


def repeated(visit):
    """The share of a reply's runs of 12 words that came before, in the request or in the reply. A draft guesses such text almost whole."""
    asked = json.loads(visit.get("request_body") or "{}").get("messages") or []
    before = " ".join(f"{one.get('reasoning_content') or ''} {one['content']}" for one in asked).split()
    words = before + f"{visit['reasoning']} {visit['text']}".split()
    seen, again, total = set(), 0, 0
    for end in range(RUN, len(words) + 1):
        run = tuple(words[end - RUN:end])
        if end - RUN >= len(before):  # Whole in the reply
            again, total = again + (run in seen), total + 1
        seen.add(run)
    return again / total if total else None


def reasons(visit):
    """Whether the reply has reasoning. It has a field of its own, but from lwied before 0.56.0, where it came in the text before </think>."""
    if visit["reasoning"].strip():
        return True
    if visit["series"].startswith("E") and "</think>" not in visit["text"]:  # Asked for without reasoning, so lwied's text is the reply
        return False
    return visit["engine"] == "lwie" and not from_defaults(visit) and bool(visit["text"].partition("</think>")[0].strip())


def from_defaults(visit):
    """Whether this visit asked LWIE for nothing beside the reply. Every tree before 0.56.0 was asked for its passes."""
    return visit["engine"] == "lwie" and visit.get("details") is False


def per(milliseconds):
    return None if milliseconds is None else milliseconds / 1e3


def facts(visit):
    """The figures of a visit."""
    engine, count = visit["engine"], visit["usage"].get("completion_tokens")
    problems = [problem for problem in visit["problems"] if "output tokens" not in problem]
    passes = cycles(visit, engine)
    rate = visit.get("tok_s")
    swaps = [swap_bytes(row.get("swap")) for row in visit["slow"]] + [swap_bytes(visit[side].get("swapusage")) for side in ("before", "after")]
    return {
        **{name: visit.get(name) for name in ("engine", "stage", "process", "round", "series", "prompt", "tok_s", "ttft_s", "request_s", "peak_footprint_bytes", "peak_metal_bytes", "finish")},
        "tokens": count,
        "prompt_tokens": visit["usage"].get("prompt_tokens"),
        "cached_tokens": (visit["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
        "seed": visit.get("result", {}).get("seed"),
        "slots": (visit.get("result", {}).get("experts") or {}).get("slots"),
        "pass_rows": [len(one["parents"]) for one in visit.get("result", {}).get("passes") or []],
        "reply_sha256": hashlib.sha256((visit["reasoning"] + visit["text"]).encode()).hexdigest(),
        "experts_read": (visit.get("result", {}).get("experts") or {}).get("read"),
        "prompt_experts_read": (visit.get("result", {}).get("experts") or {}).get("prompt_read"),  # `read` leaves them out
        "prompt_s": per(visit.get("result", {}).get("prompt_ms")),
        "session_s": per(visit.get("result", {}).get("session_ms")),
        "eighth_s": eighth(visit),
        "early_misses": early_misses(visit),
        "cycles": passes,
        "copied": copied(visit),
        "tokens_per_cycle": (count - 1) / passes if passes and count else None,
        "ms_per_cycle": 1e3 * (count - 1) / rate / passes if passes and rate else None,
        "wired_peak_bytes": max((row["wired"] for row in visit["slow"] if row.get("wired")), default=None),  # `read` takes off what was wired before the process
        "peak_swap_bytes": max((swap for swap in swaps if swap is not None), default=None),
        "reasoning": reasons(visit),
        "repeated": repeated(visit),
        "short": bool(count) and count < visit["limit"],
        # A reply that ends early counts. One with an error or with tokens from a cache does not.
        "left_out": "; ".join(problems),
        "refused": bool(problems) and all(problem.startswith(NOT_STEADY) for problem in problems),  # The testbed alone left it out
    }


# Statistics


def by_process(rows, metric):
    found = {}
    for row in rows:
        if row[metric] is not None:
            found.setdefault(row["process"], []).append(row[metric])
    return found


def place(process):
    """What a process has in common with its neighbor of the other engine: `main-lwie-2~1` and `main-splash-2` are `main-2`.

    A plan alternates the engines, so that the processes with one number run one after the other.
    A process of another session has no place.
    """
    found = re.fullmatch(r"(.+)-(?:lwie-uses|lwie-default|lwie|splash-all|splash)(-\d+)(?:~\d+)?", process)
    return found and found[1] + found[2]


def contrast(ours, theirs):
    """The difference of two engines from the visits of each process, over neighbors where all processes have one."""
    one, other = ({place(process): group for process, group in side.items()} for side in (ours, theirs))
    if None not in one and one.keys() == other.keys():
        return difference([one[name] for name in one], [other[name] for name in one], paired=True)
    return difference(list(ours.values()), list(theirs.values()))


def draw(count, random):
    """Which processes each sample of the bootstrap takes."""
    return random.integers(count, size=(DRAWS, count))


def medians(groups, random, chosen=None):
    """Medians of samples drawn from the processes, then from the visits of each."""
    sizes = np.array([len(group) for group in groups])
    values = np.zeros((len(groups), sizes.max()))
    for index, group in enumerate(groups):
        values[index, : len(group)] = group
    chosen = draw(len(groups), random) if chosen is None else chosen
    # A process with fewer visits gives as many draws as the others, so each process weighs the same.
    places = random.random((*chosen.shape, sizes.max())) * sizes[chosen][..., None]
    return np.median(values[chosen[..., None], places.astype(int)].reshape(DRAWS, -1), axis=1)


def spread(groups):
    """The mean of the process medians, its squared standard error and Student's t."""
    centers = [statistics.median(group) for group in groups]
    return statistics.mean(centers), statistics.variance(centers) / len(centers), T[min(len(centers) - 1, len(T)) - 1]


def interval(groups):
    """95% interval of a median: the wider of the bootstrap and Student's t, as in issue #42."""
    if len(groups) < 2:
        return None
    low, high = np.percentile(medians(groups, np.random.default_rng(42)), [2.5, 97.5])
    center, error, t = spread(groups)
    reach = t * error**0.5
    return (float(low), float(high)) if high - low > 2 * reach else (center - reach, center + reach)


def difference(ours, theirs, paired=False):
    """LWIE less Splash: the medians' difference and a 95% interval that holds those of both methods.

    `paired` says that the processes at one index ran one after the other. Both methods then
    follow the differences of the pairs, which a slow drift of the machine hardly moves.
    Otherwise Student's t has the degrees of freedom of the engine with fewer processes,
    which is the careful choice.
    """
    if min(len(ours), len(theirs)) < 2:
        return None
    middle = [statistics.median(value for group in groups for value in group) for groups in (ours, theirs)]
    random = np.random.default_rng(95)
    pairs = draw(len(ours), random) if paired else None
    low, high = np.percentile(medians(ours, random, pairs) - medians(theirs, random, pairs), [2.5, 97.5])
    if paired:
        center, error, t = spread([[statistics.median(own) - statistics.median(their)] for own, their in zip(ours, theirs, strict=True)])
        reach = t * error**0.5
    else:
        (one, own, t), (other, their, u) = spread(ours), spread(theirs)
        center, reach = one - other, max(t, u) * (own + their) ** 0.5
    return {"paired": paired, "value": middle[0] - middle[1], "share": (middle[0] - middle[1]) / middle[1], "low": min(float(low), center - reach), "high": max(float(high), center + reach)}


def half_widths(rows):
    """Half the interval of the difference in tokens/s for each prompt of series L, and nothing about its place."""
    found = {}
    for prompt in SHORT:
        own = [row for row in rows if (row["series"], row["prompt"]) == ("L", prompt) and counts(row) and length_of(row) == "main"]
        change = contrast(*(by_process([row for row in own if row["engine"] == engine], "tok_s") for engine in NAMES))
        found[prompt] = (change["high"] - change["low"]) / 2 if change else None
    return found


def verdict(change, better):
    if change is None:
        return "not decided"
    if change["low"] > 0:
        return BETTER[better][0]
    return BETTER[better][1] if change["high"] < 0 else "no difference shown"


def compare(rows, metric):
    """One figure of one cell in both engines."""
    sides = {}
    for engine in NAMES:
        processes = by_process([row for row in rows if row["engine"] == engine], metric)
        groups = list(processes.values())
        values = [value for group in groups for value in group]
        sides[engine] = {
            "visits": len(values),
            "processes": len(groups),
            "median": statistics.median(values) if values else None,
            "low": min(values, default=None),
            "high": max(values, default=None),
            "interval": interval(groups),
            "process_medians": [statistics.median(group) for group in groups],
            "groups": processes,
        }
    change = contrast(sides["lwie"].pop("groups"), sides["splash"].pop("groups"))
    return {**sides, "difference": change, "verdict": verdict(change, METRICS[metric][2])}


# Acceptance


def speed(cells, planned, waiting=()):
    """LWIE's median above Splash's on each short prompt of series L, by more than the noise.

    `planned` has the visits that the plan and its added blocks give each prompt. A prompt
    in `waiting` may still get a block, and nothing is decided about it before.
    """
    notes, marks = [], []
    for prompt in SHORT:
        cell, wanted = cells.get(("L", prompt), {}).get("tok_s"), planned[prompt]
        fewest = min((cell[engine]["visits"] for engine in NAMES), default=0) if cell else 0
        if not cell or cell["difference"] is None or fewest < wanted:
            marks.append(None)
            notes.append(f"`{prompt}`: {fewest} of {wanted} visits in one engine" if cell else f"`{prompt}`: not measured")
            continue
        if prompt in waiting:
            marks.append(None)
            notes.append(f"`{prompt}`: the run has not decided yet whether it needs more visits")
            continue
        marks.append(cell["verdict"] == "LWIE higher")
        notes.append(f"`{prompt}`: {cell['verdict']}, {signed(cell['difference'], 1)} tokens/s")
    return joined(marks), notes


def memory(rows, processes, ceiling):
    """The peak footprint of every visit under the ceiling at every length, and no swap beyond that before the start."""
    marks, notes = [], []
    for name, prompts in LENGTHS.items():
        peaks = [row["peak_footprint_bytes"] for row in rows if row["engine"] == "lwie" and row["prompt"] in prompts and row["peak_footprint_bytes"]]
        marks.append(max(peaks) < ceiling if peaks else None)
        notes.append(f"{name}: highest of {len(peaks)} visits {max(peaks) / 1e9:.2f} GB" if peaks else f"{name}: not measured")
    for engine, name in NAMES.items():
        grown = [row["swap_growth_bytes"] for row in processes if row["engine"] == engine]
        known = grown and None not in grown
        if engine == "lwie":
            marks.append(max(grown) <= 0 if known else None)
        elif not known:
            continue
        notes.append(f"swap, {name}: grew in {sum(one > 0 for one in grown)} of {len(grown)} processes, at most {max(grown) / (1 << 20):+.1f} MiB over the state before the start{'' if engine == 'lwie' else '. It decides nothing'}" if known else "swap: not measured")
    return joined(marks), notes


def faithful(record):
    """The recorded passes of the loop and the prompt pass reach the mark of issue #43."""
    routes, notes, marks = (record or {}).get("routes", []), [], []
    for kind, name in (("mix", "passes of the L visits"), ("prompt", "prompt pass")):
        own = [route for route in routes if route["kind"] == kind]
        if not own:
            marks.append(None)
            notes.append(f"{name}: not measured")
        for route in own:
            report = route.get("report")
            marks.append(bool(report and report["passes"]))
            notes.append(f"{route['name']}: {report['overall']['same_top']:.2%} same first choice, {report['overall']['overlap']:.2%} overlap" if report else f"{route['name']}: {route['error']}")
    return joined(marks), notes


def joined(marks):
    """Fails if a part fails, and passes only if all of them do."""
    return False if False in marks else None if None in marks or not marks else True


# The long prompts, by thousands of input tokens. The last one and its reply take all 32 extents of LWIE's keys and values.
LONG = {4: "code-4k", 32: "code-32k", 100: "code-100k", 129: "code-129k"}
DEPTH = ("code-64", "code-256", "code-1k", *LONG.values())
LENGTHS = {"Short": SHORT, **{f"{count},000 tokens": (prompt,) for count, prompt in LONG.items()}}


# Records


def lines(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def read(out, adopted=()):
    """The figures of every visit, and the processes. `adopted` holds records of Splash from another session."""
    rows, processes = [], {}
    for path in adopted:
        for visit in lines(path):
            rows.append(facts({**visit, "engine": "splash", "stage": Path(path).stem}))
    for row in rows:
        processes.setdefault(row["process"], {"process": row["process"], "engine": "splash", "stage": row["stage"], "swap_growth_bytes": None, "adopted": True})
    notes = {}
    if (out / "processes.jsonl").exists():
        for note in lines(out / "processes.jsonl"):
            notes.setdefault(note["process"], {})[note["event"]] = note
    if (out / "visits.jsonl").exists():
        judged = {(one["process"], one["start_ns"]): one for one in verdicts(out)}
        for visit in lines(out / "visits.jsonl"):
            steady = judged.get((visit["process"], visit.get("start_ns")), {})
            if not steady.get("accepted", True):
                visit["problems"].append(NOT_STEADY + "; ".join(steady["reasons"]))
            if not (adopted and visit["engine"] == "splash"):
                rows.append(facts(visit) | {"mhz": steady.get("mhz"), "gpu_c_max": steady.get("gpu_c_max")})
    judged = verdicts(out)
    for name, events in notes.items():
        start, end = events["start"], events.get("end")
        if adopted and start["engine"] == "splash":
            continue
        base, idle = start["before"]["swap_bytes"], start.get("wired_before_bytes")
        for row in rows:
            if row["process"] == name and row["wired_peak_bytes"] is not None:
                row["wired_peak_bytes"] = row["wired_peak_bytes"] - idle if idle is not None else None
        seen = [row["peak_swap_bytes"] for row in rows if row["process"] == name and row["peak_swap_bytes"] is not None]
        seen += [end["swap_after_bytes"]] if end and end["swap_after_bytes"] is not None else []
        processes[name] = {
            "process": name, "engine": start["engine"], "stage": start["stage"], "finished": bool(end),
            "failure": events.get("failed", {}).get("reason"), "identity": start["identity"], "checked": (end or {}).get("checked"),
            "free_disk_bytes": start["before"]["free_disk_bytes"], "load_s": (end or {}).get("load_s"), "slots": slots(end),
            "copies": (((end or {}).get("started") or {}).get("loaded") or {}).get("settings", {}).get("prefix_snapshots"),
            "after": start.get("after"), "started_c": (start.get("testbed") or {}).get("gpu_c"), "steady": [one for one in judged if one["process"] == name],
            "swap_growth_bytes": max(seen) - base if seen and base is not None else None,
            "swap_before_bytes": base, "swap_highest_bytes": max(seen, default=None), "swap_after_bytes": (end or {}).get("swap_after_bytes"),
        }
    # An added process also makes the visits that come before those it was added for.
    added = {f"extra{one['block']}": one["wide"] for one in extension(out)}
    for row in rows:
        if row["stage"] in added and not (row["series"] == "L" and row["prompt"] in added[row["stage"]]):
            row["left_out"] = "; ".join(filter(None, [row["left_out"], "only precedes an added visit"]))
            row["refused"] = False
        own = processes[row["process"]]
        if not (own.get("adopted") or own["finished"]):
            row["left_out"] = "; ".join(filter(None, [row["left_out"], "unfinished process"]))
            row["refused"] = False
    return rows, list(processes.values())


def verdicts(out):
    """What the testbed said about each timed visit."""
    path = out / "verdicts.jsonl"
    return list(lines(path)) if path.exists() else []


def extension(out):
    """The decisions about more visits, in order."""
    path = out / "extension.jsonl"
    return list(lines(path)) if path.exists() else []


def expected(plan, extended, wanted):
    """The visits that each prompt of series L should have, and the prompts that still wait for a decision."""
    planned, rule = dict.fromkeys(SHORT, wanted), plan.get("extension")
    if not rule:
        return planned, ()
    for one in extended:
        for prompt in one["wide"]:
            planned[prompt] += rule["blocks"][one["block"] - 1].count("lwie") * plan["stages"]["main"]["rounds"]
    if len(extended) == len(rule["blocks"]):
        return planned, ()
    return planned, extended[-1]["wide"] if extended else SHORT


def counts(row):
    """Whether a visit enters the figures. Warm-ups and checks do not."""
    return isinstance(row["round"], int) and not row["left_out"]


def slots(end):
    """The expert slots of either engine."""
    if not end:
        return None
    if "slots" in end["started"]:
        return end["started"]["slots"]
    model = end["started"]["status"].get("model") or {}
    return ((model.get("device") or {}).get("experts") or {}).get("slots")


def steadiness(rows):
    """The visits that the testbed refused, by request and engine, and the comparisons of those requests with them counted.

    An engine can lower the clock itself, so leaving its slow visits out could favor it.
    """
    kept = [row for row in rows if isinstance(row["round"], int) and length_of(row) in ("main", "depth") and (row["refused"] or not row["left_out"])]
    found = {}
    for key in dict.fromkeys((length_of(row), row["series"], row["prompt"]) for row in kept if row["refused"]):
        own = [row for row in kept if (length_of(row), row["series"], row["prompt"]) == key]
        found[key] = {"refused": {engine: sum(row["refused"] for row in own if row["engine"] == engine) for engine in NAMES},
                      **{metric: {"without": compare([row for row in own if not row["refused"]], metric), "with": compare(own, metric)} for metric in ("tok_s", "ttft_s")}}
    return found


def as_whole(row, tokens):
    """A visit with the time that its request would take with `tokens` tokens, if the reply ended before. The rate stays the measured one.

    A text to rewrite ends at the same place in both engines, so its time stays as measured.
    """
    if not row["short"] or not row["tok_s"] or row["series"] not in ("L", "G", "D"):
        return row
    return row | {"request_s": row["ttft_s"] + (tokens - 1) / row["tok_s"], "computed": True}


def reduce(rows, processes, plan, fidelity, bets, extended=(), work=()):
    """All that the report says, as data."""
    if plan.get("defaults"):  # Replies of unequal length favor the engine whose reply ends first
        rows = [as_whole(row, plan["tokens"]) for row in rows]
    counted = [row for row in rows if counts(row)]
    cells = {}
    for row in counted:
        if length_of(row) in APART:
            continue
        cells.setdefault((row["series"], row["prompt"], length_of(row)), []).append(row)
    # The short visits of the depth stage are fewer and in fresh processes, so they stay apart.
    compared = {key: {metric: compare(own, metric) for metric in METRICS} for key, own in cells.items()}
    main = {key[:2]: cell for key, cell in compared.items() if key[2] == "main"}
    depth = {key[:2]: cell for key, cell in compared.items() if key[2] == "depth"}
    first = plan["stages"].get("main")  # A plan for one question can leave it out, and then decides nothing
    wanted = first["rounds"] * first["processes"].count("lwie") if first else 0
    planned, waiting = expected(plan, extended, wanted)
    # A visit that only precedes an added one also has to stay under the ceiling.
    goals = {"Speed": speed(main, planned, waiting), "Fidelity": (None, ["not run again in this series"]) if plan.get("defaults") and not fidelity else faithful(fidelity), "Memory": memory([row for row in rows if isinstance(row["round"], int) and not with_uses(row)], [row for row in processes if not with_uses(row)], plan["memory_ceiling_bytes"])}
    if plan.get("defaults"):  # Too few replies to decide a goal
        goals = {goal: (mark if goal == "Fidelity" else None, notes) for goal, (mark, notes) in goals.items()}
    return {"rows": rows, "counted": counted, "processes": processes, "main": main, "depth": depth, "goals": goals,
            "result": joined([mark for mark, _ in goals.values()]), "fidelity": fidelity, "bets": bets, "plan": plan, "wanted": wanted, "extended": list(extended), "work": list(work),
            "start": starts([row for row in counted if length_of(row) == "start"], processes),
            "first_long": first_long(rows), "repeat": repeats(counted), "steadiness": steadiness(rows),
            "shipped": shipped([row for row in counted if length_of(row) == "shipped"]),
            "shipped_cached": [row["left_out"].count("cached prompt tokens") for row in rows if length_of(row) == "shipped"]}


# Stages outside the comparison of the engines: `start` has fresh processes and one arm with
# the file of expert uses, `repeat` has requests that ask for their own text again, and
# `shipped` compares two loads of LWIE.
APART = ("start", "repeat", "shipped")


def length_of(row):
    return next((name for name in ("depth", *APART) if (row["stage"] or "").startswith(name)), "main")


# The second figure of LWIE


ARMS = {"splash": "Splash", "lwie": "LWIE", "lwie-uses": "LWIE with the file"}
STARTS = {  # The field, its heading, its digits, and whether more (1) or less (-1) is better
    "first_tok_s": ("First reply, tokens/s", 1, 1),
    "four_tok_s": ("Mean of the first four replies, tokens/s", 1, 1),
    "first_eighth_s": ("First reply, to an eighth of its text, s", 2, -1),
    "first_request_s": ("First reply, whole request, s", 2, -1),
    "load_s": ("Load, s", 1, -1),
    "first_misses": ("Experts missing for the first 128 tokens", 0, -1),
    "first_reads": ("Experts read during the first reply", 0, -1),
    "four_reads": ("Experts read during the first four replies", 0, -1),
}


ARM_NAMES = {**ARMS, "splash-all": "Splash with `--verify-rows all`", "lwie-default": "LWIE by default"}


def arm_of(process):
    found = re.search(r"-(lwie-uses|lwie-default|lwie|splash-all|splash)-\d+(?:~\d+)?$", process)
    return found and found[1]


def with_uses(row):
    return arm_of(row["process"]) == "lwie-uses"


def starts(rows, processes):
    """The first replies of fresh processes: `{field: {arm: {place: value}}}`, with one value for each process."""
    found = {field: {arm: {} for arm in ARMS} for field in STARTS}
    visits = {}
    for row in rows:
        visits.setdefault(row["process"], []).append(row)
    loads = {row["process"]: row.get("load_s") for row in processes}
    for process, own in visits.items():
        rates, reads = [row["tok_s"] for row in own], [row["experts_read"] for row in own]
        values = {"first_tok_s": rates[0], "first_request_s": own[0]["request_s"], "load_s": loads.get(process), "first_reads": reads[0], "first_eighth_s": own[0]["eighth_s"], "first_misses": own[0]["early_misses"],
                  "four_tok_s": statistics.mean(rates) if None not in rates else None, "four_reads": sum(reads) if None not in reads else None}
        for field, value in values.items():
            if value is not None:
                found[field][arm_of(process)][place(process)] = value
    return found


def paired(ours, theirs):
    """The mean difference over neighbors, which begin with the same prompt, and its 95% interval by Student's t."""
    gaps = [ours[name] - theirs[name] for name in ours if name in theirs]
    if len(gaps) < 2:
        return None
    center, error, t = spread([[gap] for gap in gaps])
    return {"value": center, "low": center - t * error**0.5, "high": center + t * error**0.5, "count": len(gaps)}


# Replies that repeat the request


EDITS = ("edit", "edit-long", "edit-prose")


def repeats(rows):
    """Both engines on the requests to write a text again with a change, by (series, prompt)."""
    own = [row for row in rows if length_of(row) == "repeat"]
    cells, wide = {}, {}  # Against Splash as launched, and against Splash with `--verify-rows all`
    for key in ((series, prompt) for series in ("E", "EG") for prompt in EDITS):
        cell = [row for row in own if (row["series"], row["prompt"]) == key]
        if cell:
            cells[key] = {metric: compare([row for row in cell if arm_of(row["process"]) != "splash-all"], metric) for metric in METRICS}
        if any(arm_of(row["process"]) == "splash-all" for row in cell):
            wide[key] = {metric: compare([row for row in cell if arm_of(row["process"]) != "splash"], metric) for metric in METRICS}
    kept = [row["copied"] for row in own if row["copied"] is not None]
    return {"cells": cells, "wide": wide, "lengths": {key: [statistics.median(row["tokens"] for row in own if (row["series"], row["prompt"]) == key and arm_of(row["process"]) == engine) if cell["tok_s"][engine]["visits"] else None for engine in NAMES] for key, cell in cells.items()},
            "copied": statistics.median(kept) if kept else None, "reasoned": sum(row["reasoning"] for row in own)}


# LWIE as it ships


SHIPPED = {  # The field, its heading, its digits, and whether more (1) or less (-1) is better. 0 is neither
    "tok_s": ("Tokens/s", 1, 1),
    "ms_per_cycle": ("ms per cycle", 2, -1),
    "ttft_s": ("First token, s", 3, -1),
    "slots": ("Expert slots after the reply", 0, 0),
    "experts_read": ("Experts read for the request", 0, -1),
}


def shipped(rows):
    """Both loads of LWIE on each prompt: `{prompt: {field: {arm: {place: value}}}}`, how many neighbors made the same reply, and where the passes of the others part."""
    found, same, parted = {}, {}, []
    for prompt in ("code", *LONG.values()):
        own = {arm: [row for row in rows if row["prompt"] == prompt and arm_of(row["process"]) == arm] for arm in ("lwie-default", "lwie")}
        if not all(own.values()):
            continue
        found[prompt] = {field: {arm: {place(process): statistics.median(values) for process, values in by_process(side, field).items()} for arm, side in own.items()} for field in SHIPPED}
        # The k-th visit of a process to a prompt has the k-th of its neighbor beside it. `code` has several.
        sides = [{}, {}]
        for side, visits in zip(sides, own.values(), strict=True):
            for row in visits:
                side.setdefault(place(row["process"]), []).append(row)
        pairs = [(name, *pair) for name in sides[0] if name in sides[1] for pair in zip(sides[0][name], sides[1][name])]
        same[prompt] = (sum(one["reply_sha256"] == other["reply_sha256"] for _, one, other in pairs), len(pairs))
        parted += [f"`{prompt}`, {name}: {parting(one['pass_rows'], other['pass_rows'])}" for name, one, other in pairs if one["reply_sha256"] != other["reply_sha256"]]
    return {"prompts": found, "same": same, "parted": parted}


def parting(ours, theirs):
    """The first pass whose number of rows differs. A token can change with the size of its pass."""
    for index, (one, other) in enumerate(zip(ours, theirs), 1):
        if one != other:
            return f"pass {index} is the first of another size, {one} rows by default and {other} as compared"
    return "the passes have the same sizes as far as both go" if ours and theirs else "the passes are not reported"


# Text


def number(value, digits):
    return "–" if value is None else f"{value:,.{digits}f}"


def signed(change, digits):
    return f"{change['value']:+.{digits}f} ({change['low']:+.{digits}f} to {change['high']:+.{digits}f})"


def ranged(side, digits):
    if side["median"] is None:
        return "not measured"
    return f"{number(side['median'], digits)} ({number(side['low'], digits)}–{number(side['high'], digits)}), {side['visits']}"


def table(head, body, right=()):
    rule = ["---:" if place in right else "---" for place in range(len(head))]
    return ["| " + " | ".join(map(str, row)) + " |" for row in (head, rule, *body)]


def ordered(cells):
    order = [(series, prompt) for series in "LG" for prompt in SHORT] + [(series, prompt) for series in "DT" for prompt in DEPTH]
    return [(key, cells[key]) for key in order if key in cells]


def comparison(cells, metric):
    _, digits, _ = METRICS[metric]
    body = []
    for (series, prompt), cell in cells:
        one = cell[metric]
        change = one["difference"]
        body.append([f"{series} `{prompt}`", ranged(one["lwie"], digits), ranged(one["splash"], digits),
                     f"{signed(change, digits)}, {change['share']:+.1%}" if change else "–", one["verdict"]])
    return table(["Series and prompt", "LWIE", "Splash", "LWIE less Splash", "What it shows"], body)


def noise(cells):
    body = []
    for (series, prompt), cell in cells:
        for engine, name in NAMES.items():
            side = cell["tok_s"][engine]
            if side["visits"]:
                reach = side["interval"]
                body.append([f"{series} `{prompt}`", name, ", ".join(number(value, 1) for value in side["process_medians"]), f"{reach[0]:.1f}–{reach[1]:.1f}" if reach else "–"])
    return table(["Series and prompt", "Engine", "Medians of the processes, in order", "95% interval"], body)


def unseen(plan):
    """What "no difference shown" leaves open."""
    if "extension" not in plan:
        return []
    leads = ", ".join(f"{lead} on `{prompt}`" for prompt, lead in plan["extension"]["smallest_lead_tok_s"].items())
    return ["", f"The series is sized to show a lead of this many tokens/s: {leads}. A smaller true lead can print as \"no difference shown\", which does not mean that LWIE is not faster."]


def fresh_note(found):
    return " The table and the goal also hold the visits of new processes without the file of expert uses." if any(length_of(row) == "start" for row in found["counted"]) else ""


def two_figures(found):
    if "start" not in found["plan"]["stages"]:
        return []
    if not any(any(found["start"][field].values()) for field in STARTS):
        return ["", "**LWIE has one figure here.** This acceptance and every table take LWIE without the file of expert uses, so its processes start knowing nothing of earlier replies, as Splash's do. A second figure, with the file, was planned and has not run."]
    return ["", "**LWIE has two figures.** This acceptance and the tables of speed, latency and memory take LWIE without the file of expert uses, so its processes start knowing nothing of earlier replies, as Splash's do. "
            "The second figure is [LWIE with the file](#lwie-with-the-file-of-expert-uses), which Splash has no counterpart for. It decides nothing here."]


def start_part(found):
    """The second figure, beside both engines without the file."""
    texts = found["plan"].get("uses_texts", {})
    text = ["By default LWIE keeps a small file with the experts that earlier replies used, and fills its store by it when it loads. Splash has nothing like it. "
            f"In this section alone, one arm of LWIE loads such a file. It has seen {len(texts)} recorded sessions ({', '.join(f'`{name}`' for name in texts)}), which answer other prompts than the measured ones, though of the same two kinds, code and prose. "
            "Text of another kind gains less. Every process loads its own copy of one frozen file, so no measured reply reaches a later process.",
            "", "Each process is new and makes one reply to each short prompt with the settings of series L, without a warm-up. Three processes, one of each arm, run one after another and begin with the same prompt.", ""]
    body, gaps = [], []
    for field, (words, digits, better) in STARTS.items():
        arms = found["start"][field]
        if not any(arms.values()):
            continue
        shown = lambda values: f"{number(statistics.median(values), digits)} ({number(min(values), digits)}–{number(max(values), digits)}), {len(values)}" if values else "–"  # noqa: E731, B023
        body.append([words, *(shown(list(arms[arm].values())) for arm in ARMS)])
        row = [words]
        for ours, theirs in (("lwie-uses", "lwie"), ("lwie-uses", "splash"), ("lwie", "splash")):
            change = paired(arms[ours], arms[theirs])
            word = "" if change is None else ", better" if better * change["low"] > 0 and better * change["high"] > 0 else ", worse" if better * change["low"] < 0 and better * change["high"] < 0 else ", no difference shown"
            row.append(f"{signed(change, digits)}{word}" if change else "–")
        gaps.append(row)
    if not body:
        return [*text, "Not measured."]
    text += ["The median over the processes, their range and their number:", "", *table(["Figure", *ARMS.values()], body), "",
             "The mean difference between neighbors, with its 95% interval by Student's t:", "",
             *table(["Figure", "With the file less without", "With the file less Splash", "Without the file less Splash"], gaps), "",
             "Each figure of the first reply is taken over the four prompts together, and each prompt comes first in as many processes of every arm. The prompts differ, so the range is wide. "
             "By the estimate of the protocol, a gain under about 9 tokens/s in the first reply, or 4.5 in the mean of four, can stay unseen. "
             "`Load` runs from the start of the server until it takes requests. LWIE fills its store within it. "
             "An eighth of the text is about 128 tokens. The file decides which experts are in memory at the start. By design it changes no token."]
    return text


def reach_of(counts):
    low, high = min(counts), max(counts)
    return str(low) if low == high else f"{low} to {high}"


def repeat_part(found):
    """Requests whose reply is mostly their own text, where both engines can copy their guesses."""
    own = found["repeat"]
    text = ["Three requests give a text and ask for it again with a small change: a file of code (`edit`), a longer one (`edit-long`) and prose (`edit-prose`). Reasoning is off. "
            "E has temperature 1.0, top-p 0.95, top-k 20 and EG temperature 0. An engine can guess the next tokens from the text of the request here, at almost no cost. "
            "Splash does so in every such request, and no option turns it off. " + ("How many copied tokens it checks follows from the rows of a cycle, so it also runs with `--verify-rows all`, which always takes the most. Its launch leaves that at `auto`. " if own["wide"] or not own["cells"] else "") +
            "**These figures stand apart.** They hold for replies that repeat their request and for no others. They are in no other table, and the acceptance does not use them.", ""]
    if not own["cells"]:
        return [*text, "Not measured."]
    cells = list(own["cells"].items())
    counts = [("LWIE", "cells", "lwie"), ("Splash as launched", "cells", "splash"), ("Splash with `--verify-rows all`", "wide", "splash")]
    counts = [(name, [cell["tok_s"][engine] for cell in own[group].values()]) for name, group, engine in counts if own[group]]
    text += ["Visits to each request: " + ", ".join(f"{name} {reach_of([side['visits'] for side in sides])} in {reach_of([side['processes'] for side in sides])} processes" for name, sides in counts) + ".", ""]
    usual = found["plan"].get("defaults")
    for metric in ("tok_s", "ttft_s", "request_s") if usual else ("tok_s", "tokens_per_cycle", "ms_per_cycle", "request_s"):
        text += [f"**{METRICS[metric][0]}**", "", *comparison(cells, metric), ""]
    if own["wide"]:
        for metric in ("tok_s", "request_s"):
            text += [f"**{METRICS[metric][0]}, against Splash with `--verify-rows all`**", "", *comparison(list(own["wide"].items()), metric), ""]
        best = []
        for key, cell in cells:
            sides = [found["repeat"][name].get(key, {}).get("tok_s", {}).get("splash", {}).get("median") for name in ("cells", "wide")]
            if None not in sides:
                best.append(f"{key[0]} `{key[1]}` {'the launch' if sides[0] >= sides[1] else '`all`'}")
        text += [f"Splash's higher median comes from: {', '.join(best)}. Compare LWIE with that one.", ""] if best else []
    lengths = [f"{series} `{prompt}` {number(ours, 0)} and {number(theirs, 0)}" for (series, prompt), (ours, theirs) in own["lengths"].items()]
    text += [f"Median tokens of a reply, LWIE and Splash: {', '.join(lengths)}. A reply ends where the text does, so a request's time depends on its length too."]
    if not usual:
        text += ["", "LWIE did not report copied tokens, so this may be LWIE without copied guesses." if own["copied"] is None else f"LWIE kept {number(own['copied'], 0)} copied tokens in the median reply."]
    if own["reasoned"]:
        text += ["", f"**{own['reasoned']} replies have reasoning although the request turned it off.**"]
    return text


def shipped_part(found):
    """What LWIE's default settings cost beside the settings of the comparison."""
    text = ["The comparison loads LWIE with prefix reuse off, so that every prompt is read whole. What ships also keeps a file of expert uses, which every process here starts without, and up to three copies of its state for a prompt of 256 tokens or more. They serve the next turn of a conversation, and hold memory that the expert store has here. "
            "This section compares both loads of LWIE, without Splash. Both make the same request, at temperature 0 and with one fixed seed, so that the replies should be the same and only their time differ. The count of equal replies below says whether that holds. "
            "Nothing is reused in either: a short prompt comes between the long ones. So this shows what the default costs and not what it gains on a second turn. It decides nothing in the acceptance, except that these visits also have to stay under the memory ceiling.", ""]
    cells = found["shipped"]["prompts"]
    if not cells:
        return [*text, "Not measured."]
    body = []
    for prompt, fields in cells.items():
        for field, (words, digits, better) in SHIPPED.items():
            ours, theirs = fields[field]["lwie-default"], fields[field]["lwie"]
            if not ours or not theirs:
                continue
            middle = [statistics.median(side.values()) for side in (ours, theirs)]
            change = paired(ours, theirs)
            if change is None:
                body.append([f"`{prompt}`", words, *(number(value, digits) for value in middle), "–", "not decided"])
                continue
            clear = 1 if change["low"] > 0 else -1 if change["high"] < 0 else 0
            word = "–" if not better else {1: "the default is better", -1: "**the default is worse**", 0: "no difference shown"}[clear * better]
            share = f", {change['value'] / middle[1]:+.1%}" if middle[1] else ""
            body.append([f"`{prompt}`", words, *(number(value, digits) for value in middle), signed(change, digits) + share, word])
    text += ["Medians over the processes, and the mean difference between neighbors with its 95% interval by Student's t:", "",
             *table(["Prompt", "Figure", "Default settings", "As compared", "Default less as compared", "What it shows"], body), ""]
    same = [f"`{prompt}` {equal} of {count}" for prompt, (equal, count) in found["shipped"]["same"].items()]
    cached = found["shipped_cached"]
    text += [f"{sum(cached)} of {len(cached)} visits found cached prompt tokens" + (", as they should." if not any(cached) else ". **None should, and they are left out.**"), ""]
    parted = ["", "Where the replies differ, the sizes of the passes say:", "", *(f"- {line}." for line in found["shipped"]["parted"])] if found["shipped"]["parted"] else []
    return [*text, f"Pairs of visits with the same reply: {', '.join(same)}. Where the replies differ, the difference in time also holds that of the texts, and the expert slots are the figure that does not depend on it. "
            "`code` is under 256 tokens and makes no copy, so a difference there is noise.", *parted]


def paired_note(found):
    pairs = {cell["tok_s"]["difference"]["paired"] for part in ("main", "depth") for cell in found[part].values() if cell["tok_s"]["difference"]}
    if pairs == {True}:
        return "Each process of LWIE is paired with its neighbor of Splash, and both methods follow the differences of the pairs. " + ("In `depth` the two share their place in the order and the length of the text, to three tokens, and not the text. " if found["plan"].get("new_texts") else "")
    return "The processes are not paired, or not all of them. " if pairs else ""


FIRST_TURNS = "T, first"  # The second turns that a repeat replaces


def joined_turns(args, rows, processes):
    """The second turns of the run in `args.turns` in the place of those of the series, which stay in a table."""
    own, others = read(args.turns)
    rows = [row | {"series": FIRST_TURNS} if row["series"] == "T" else row for row in rows]
    return rows + [row for row in own if row["series"] == "T"], processes + others


def second_turns(found, series="T"):
    """The first token of a follow-up, which either engine can start from what it kept of the first turn."""
    own, body = [row for row in found["counted"] if row["series"] == series], []
    for prompt in DEPTH:
        for engine, name in NAMES.items():
            side = [row for row in own if (row["prompt"], row["engine"]) == (prompt, engine)]
            if side:
                columns = [([row[field] or 0 for row in side], digits) for field, digits in (("prompt_tokens", 0), ("cached_tokens", 0), ("ttft_s", 3))]
                body.append([f"`{prompt}`", name, *(ranged({"median": statistics.median(values), "low": min(values), "high": max(values), "visits": len(values)}, digits) for values, digits in columns)])
    if not body:
        return []
    text = ["**The second turn (T)**" if series == "T" else "**The second turn in the series itself, before the repeat**", ""]
    if series == "T":
        text += ["It sends the first turn again with its whole reply and a short request. An engine reads what it did not keep.", "", *([found["turns"], ""] if found.get("turns") else [])]
    text += [*table(["First turn", "Engine", "Tokens of the prompt", "Not read again", "First token, s"], body), ""]
    return text + (second_turns(found, FIRST_TURNS) if series == "T" else [])


def visits_part(found):
    """How many visits each prompt of series L had, and why."""
    rule, taken = found["plan"].get("extension"), found["extended"]
    if not rule or not taken:
        return []
    limit = len(rule["blocks"])
    now = half_widths(found["rows"])
    body = []
    for prompt in SHORT:
        cell = found["main"].get(("L", prompt))
        if not cell or now[prompt] is None:
            continue
        most = rule["half_width_tok_s"][prompt]
        added = [one for one in taken if prompt in one["wide"]]
        if not added:
            why = f"The planned {found['wanted']}. The interval was narrow enough"
        else:
            before = ", then ".join(f"±{one['half_widths_tok_s'][prompt]:.2f}" for one in added)
            why = f"The interval was {before} after the visits so far, so {len(added)} of at most {limit} blocks were added. " + ("It is narrow enough now" if now[prompt] <= most else "**It is still too wide at the limit**" if len(added) == limit else "**The run stopped before the next decision**")
        body.append([f"L `{prompt}`", *(cell["tok_s"][engine]["visits"] for engine in NAMES), f"±{now[prompt]:.2f}", f"±{most:.2f}", f"{rule['smallest_lead_tok_s'][prompt]}", why])
    text = table(["Series and prompt", "LWIE", "Splash", "Half the interval now, tokens/s", "Wanted", "Smallest lead to show, tokens/s", "Why this number"], body)
    return ["### Visits for each prompt", "", f"The rule was fixed before the series: a prompt whose interval of the difference is wider than wanted gets another block of processes, at most {limit}. It reads the width alone and never which engine is ahead. The width is set so that a true lead of the size given is shown at least four times in five. A smaller lead can stay unseen.", "", *text, ""]


def gigabytes(values):
    values = [value / 1e9 for value in values if value]
    return f"{statistics.median(values):.2f} ({min(values):.2f}–{max(values):.2f}), {len(values)}" if values else "not measured"


def memory_table(found):
    """The peaks of both engines, and LWIE's highest against the ceiling and against Splash's highest."""
    body, ceiling = [], found["plan"]["memory_ceiling_bytes"]
    for name, prompts in LENGTHS.items():
        own = [row for row in found["counted"] if row["prompt"] in prompts and not with_uses(row) and length_of(row) != "shipped"]
        ours, theirs = ([row["peak_footprint_bytes"] for row in own if row["engine"] == engine and row["peak_footprint_bytes"]] for engine in NAMES)
        body.append([name, gigabytes(ours), gigabytes(theirs), f"{(max(ours) - ceiling) / 1e9:+.2f}" if ours else "–", f"{(max(ours) - max(theirs)) / 1e9:+.2f}" if ours and theirs else "–"])
    return table(["Request", "LWIE, GB", "Splash, GB", "LWIE's highest less the ceiling", "LWIE's highest less Splash's highest"], body)


def bets_table(bets):
    body = []
    for bet in bets:
        measured = bet.get("measured")
        shown = f"{measured['result']} Runs: {measured['runs']}. Spread: {measured['spread']}. {measured['evidence']}" if measured else "not measured"
        body.append([f"{bet['bet']}. {bet['what']}", bet["estimate"], bet["ticket"], shown, {True: "yes", False: "no", None: "not decided"}[bet.get("default")]])
    return table(["Bet", "Estimate in #54", "Ticket", "Measured", "On by default"], body)


def loop_note(record, work):
    """Whether the passes of a replay are like those of the service, if they come from the loop's own program."""
    ours = [source["rows_a_pass"] for route in record["routes"] for source in route.get("visits") or [] if "rows_a_pass" in source]
    served = [row for row in work if row["series"] == "L" and row["prompt"] in SHORT and row["round"] != "warm-up" and row["cycles"]]
    if not ours:
        return []
    beside = f", and the service's {sum(row['rows'] for row in served) / sum(row['cycles'] for row in served):.2f} on the same prompts (L)" if served else ""
    return ["", f"The passes of the replays come from the loop's own program at the same commit, because the service does not list them. It holds the draft's tables in memory, so its expert store is a little smaller. Its passes have {statistics.mean(ours):.2f} rows in the mean{beside}."]


def fidelity_part(record, work=()):
    if not record:
        return ["Not measured."]
    body = []
    for route in record["routes"]:
        report = route.get("report")
        if not report:
            body.append([route["name"], "–", "–", "–", route["error"]])
            continue
        overall = report["overall"]
        body.append([route["name"], overall["positions"], f"{overall['same_top']:.2%}", f"{overall['overlap']:.2%}", MARK[report["passes"]]])
    text = table(["Route", "Positions", "Same first choice", "Shared odds", "Against the mark"], body)
    text += ["", f"The mark is {0.98 * record['own']['same_top']:.2%} of first choices or {0.98 * record['own']['overlap']:.2%} of shared odds, 98% of Splash's agreement with itself. Plain steps are shown for comparison and decide nothing.", *loop_note(record, work)]
    scored = [(route["name"], route["report"]["kinds"]) for route in record["routes"] if route.get("report")]
    text += ["", "**Code and prose apart.** The mark holds for all positions together, and neither kind has one of its own. Agreement on prose is lower than on code for Splash with itself too, so read each beside that line:", ""]
    kinds = list(record["own_kinds"])
    text += table(["Route", *(f"{kind}, {name}" for kind in kinds for name in ("first choice", "shared odds"))],
                  [[name, *(f"{own[kind][count]:.2%}" for kind in kinds for count in ("same_top", "overlap"))] for name, own in [("Splash with itself", record["own_kinds"]), *scored]])
    used = [(route["name"], route["sizes"]) for route in record["routes"] if route["sizes"]]
    if used:
        widths = sorted({size for _, own in used for size in own}, key=int)
        text += ["", "Share of the positions that passes of each number of rows scored:", ""]
        text += table(["Route", *widths], [[name, *(f"{own.get(size, 0) / sum(own.values()):.1%}" for size in widths)] for name, own in used])
    return text


def gpu(row):
    """The state of the GPU during the timed visits of a process, from the testbed."""
    seen = row.get("steady") or []
    clocks = [one for one in seen if one["accepted"] and "mhz" in one]
    busy = sum(one["busy_s"] for one in clocks)
    return [number(row.get("started_c"), 0),
            f"{sum(one['mhz'] * one['busy_s'] for one in clocks) / busy:.0f} ({min(one['mhz_min'] for one in clocks):.0f}) of {clocks[0]['mhz_top']:.0f}" if clocks else "–",
            sum(not one["accepted"] for one in seen) if seen else "–"]


def conditions(found):
    body = []
    for row in found["processes"]:
        if row.get("adopted"):
            continue
        grown, checked = row["swap_growth_bytes"], row["checked"]
        body.append([row["process"], NAMES[row["engine"]], f"{row['free_disk_bytes'] / (1 << 30):.1f}", row["slots"] or "–", number(row["load_s"], 1),
                     ARM_NAMES.get(row.get("after"), "–"), *gpu(row),
                     "–" if grown is None else f"{grown / (1 << 20):+.1f}", "passed" if checked == [] else "–", "complete" if row["finished"] else f"left out: {row['failure'] or 'interrupted'}"])
    return table(["Process", "Engine", "Free disk, GiB", "Expert slots", "Load, s", "Starts after", "GPU at the start, °C", "GPU clock, MHz: mean (lowest)", "Visits not steady", "Swap over the state before, MiB", "Independent replies", "State"], body)


def steady_part(found):
    """Whether leaving out the visits without a steady Mac decided anything."""
    if not found["plan"].get("testbed"):
        return []
    text = ["", "**Visits without a steady Mac.** The rule looks at the GPU's clock, which an engine lowers itself when it loads the GPU more. So it could leave out the slow visits of one engine. "]
    shares = [one["clock_share"] for row in found["processes"] for one in row.get("steady") or [] if one["accepted"] and "clock_share" in one]
    if shares:  # Half seconds with a pause of the GPU show no clock
        text = ["", f"The clock was read during {statistics.median(shares):.0%} of a counted visit in the median, and {min(shares):.0%} in the lowest. For the rest the temperature and the fan decide alone.", *text]
    if not found["steadiness"]:
        return [*text[:-1], text[-1] + "It left out none in `main` and `depth`."]
    text[-1] += "Each request with such a visit is compared here without them, as in the tables, and with them. If both lines show the same, the rule decided nothing."
    body = []
    for (stage, series, prompt), one in found["steadiness"].items():
        for metric in ("tok_s", "ttft_s"):
            words, digits, _ = METRICS[metric]
            shown = [f"{signed(side['difference'], digits)}, {side['verdict']}" if side["difference"] else "not decided" for side in (one[metric]["without"], one[metric]["with"])]
            same = one[metric]["without"]["verdict"] == one[metric]["with"]["verdict"]
            body.append([f"{stage}, {series} `{prompt}`", *(one["refused"][engine] for engine in NAMES), words, *shown, "yes" if same else "**no**"])
    return [*text, "", *table(["Request", "LWIE left out", "Splash left out", "Figure", "LWIE less Splash without them", "With them", "Same result"], body)]


def irregular(found):
    """Replies that differ from the plan, counted by cell."""
    text = []
    out = [row for row in found["rows"] if row["left_out"]]
    causes = {}
    for row in out:
        causes[(NAMES[row["engine"]], row["left_out"])] = causes.get((NAMES[row["engine"]], row["left_out"]), 0) + 1
    text += [f"- {count} visits of {engine} left out: {cause}." for (engine, cause), count in sorted(causes.items())] or ["- No visit is left out."]
    for engine, name in NAMES.items():
        own = [row for row in found["counted"] if row["engine"] == engine and length_of(row) not in APART]
        for field, words in (("short", "ended before the limit"), ("reasoning", "have no reasoning")):
            where = {}
            for row in own:
                if row[field] == (field == "short"):
                    where[f"{row['series']} `{row['prompt']}`"] = where.get(f"{row['series']} `{row['prompt']}`", 0) + 1
            text.append(f"- {name}: {sum(where.values())} of {len(own)} replies {words}" + (f" ({', '.join(f'{cell} {count}' for cell, count in sorted(where.items()))})." if where else ".") + (" They count like the others." if where else ""))
    for stage, words in (("start", "New processes, all arms"), ("repeat", "Replies that repeat the request, without reasoning as asked"), ("shipped", "Both loads of LWIE with a fixed seed")):
        own = [row for row in found["counted"] if length_of(row) == stage]
        if own:
            text.append(f"- {words}, counted apart: {sum(row['short'] for row in own)} of {len(own)} replies ended before the limit and {sum(not row['reasoning'] for row in own)} have no reasoning.")
    return text


def deep(cells):
    """Plain words for the long prompts, which may lose without failing the version."""
    text = []
    for (series, prompt), cell in cells:
        if series != "D":
            continue
        for metric, words in (("ttft_s", "first token"), ("tok_s", "generation rate")):
            one = cell[metric]
            pair = [one[engine]["median"] for engine in NAMES]
            if None in pair:
                text.append(f"- `{prompt}`, {words}: not measured in both engines.")
                continue
            worse = pair[0] < pair[1] if metric == "tok_s" else pair[0] > pair[1]
            digits = METRICS[metric][1]
            shown = one["verdict"] not in ("no difference shown", "not decided")
            words_for = f"**LWIE is {'slower' if worse else 'faster'}**" if shown else f"LWIE's median is {'worse' if worse else 'not worse'}, and the visits show no difference"
            text.append(f"- `{prompt}`, {words}: {words_for}, {number(pair[0], digits)} against {number(pair[1], digits)}.")
    return text or ["Not measured."]


def first_long(rows):
    """The first long visit of each process of `depth`, by prompt. It enters no other figure."""
    own = [row for row in rows if (row["round"], row["series"]) == ("warm-up", "D") and length_of(row) == "depth" and not row["left_out"]]
    return [(("D", prompt), {"ttft_s": compare([row for row in own if row["prompt"] == prompt], "ttft_s")}) for prompt in DEPTH if any(row["prompt"] == prompt for row in own)]


def first_token(found):
    """The time of the first token, and the engine's own part of it."""
    body = []
    for prompt in DEPTH:
        own = [row for row in found["counted"] if row["prompt"] == prompt and length_of(row) == "depth" and row["engine"] == "lwie" and None not in (row["prompt_s"], row["ttft_s"])]
        if own:
            parts = [[row["ttft_s"] for row in own], [row["prompt_s"] for row in own], [row["session_s"] for row in own], [row["ttft_s"] - row["prompt_s"] - row["session_s"] for row in own]]
            body.append([f"`{prompt}`", *(f"{statistics.median(part):.3f}" for part in parts), len(own)])
    return table(["Prompt", "First token", "The engine reads the prompt", "It makes the state", "The rest", "Visits"], body) if body else ["LWIE reported no time of its own."]


def work_part(found):
    """Cycles, experts and slots. LWIE's come from replies that nobody timed, Splash's cycles from the timed visits."""
    body = []
    for key in dict.fromkeys((row["stage"], row["series"], row["prompt"]) for row in found["work"]):
        own = [row for row in found["work"] if (row["stage"], row["series"], row["prompt"]) == key and row["cycles"] and row["round"] != "warm-up"]
        timed = {arm: [row for row in found["counted"] if (length_of(row), row["series"], row["prompt"], arm_of(row["process"])) == (*key, arm)] for arm in NAMES}
        if not own or not all(timed.values()):
            continue
        each = [statistics.median(row["loop_tokens"] / row["cycles"] for row in own), statistics.median(row["tokens_per_cycle"] for row in timed["splash"])]
        rates = [statistics.median(row["tok_s"] for row in timed[arm]) for arm in NAMES]
        tokens = sum(row["loop_tokens"] for row in own)
        body.append([f"{key[1]} `{key[2]}`", *(f"{one:.2f}" for one in each), *(f"{1e3 * one / rate:.1f}" for one, rate in zip(each, rates, strict=True)),
                     f"{sum(row['missing_experts'] for row in own) / tokens:.2f}", f"{statistics.median(row['slots'] for row in own):,.0f}", len(own)])
    if not body:
        return []
    return ["The service names no cycles to its HTTP clients. So after the timed series one more process of the same build for each stage made LWIE's requests again through the control socket, in the order of a timed process. That gives the engine's own counts, and nothing in it was timed. "
            "**These are other replies than the timed ones**, and L and E draw other texts. So LWIE's time per cycle is rough: the tokens of a cycle of these replies divided by the rate of the timed ones. Splash's cycles and rate come from the same visits. The slots are those after the reply.", "",
            *table(["Request", "LWIE, tokens a cycle", "Splash, tokens a cycle", "LWIE, ms a cycle", "Splash, ms a cycle", "LWIE, experts read a token", "LWIE, expert slots", "LWIE's counted replies"], body)]


def equal_length(tokens):
    return f"A request on a new text is timed for {tokens:,} tokens in both engines. If its reply ended before, its time is computed: the first token, and the rest at the measured rate."


def short_series(processes, scored=False):
    """What opens the report of LWIE's default settings. The settings come from the service's own answer."""
    kept = sorted({row.get("copies") for row in processes if row["engine"] == "lwie" and row.get("finished")} - {None})
    copies = f" By its own answer LWIE ran with `prefix_snapshots` {' and '.join(map(str, kept))}, the copies that it keeps of a prompt's state." if kept else ""
    return ("**This short series decides no acceptance.** It has " + ("8 replies for each point." if scored else "4 to 8 replies for each point, and the fidelity of this build was not scored.") + copies
            + " Every process of LWIE starts without a file of expert uses, as for a new user.")


def write(found, title, warning=None, about=None):
    main, depth, usual = ordered(found["main"]), ordered(found["depth"]), found["plan"].get("defaults")
    text = [f"# {title}", ""]
    if warning:
        text += [f"**{warning}**", ""]
    if about:
        text += [about, ""]
    text += [short_series(found["processes"], bool(found["fidelity"])), ""] if usual else ["**The acceptance is not decided.**" if found["result"] is None else f"**The version {MARK[found['result']]} the acceptance.**", ""]
    text += table(["Goal", "Result", "What decided it"], [[goal, f"**{MARK[mark]}**", "<br>".join(notes)] for goal, (mark, notes) in found["goals"].items()])
    text += unseen(found["plan"])
    text += two_figures(found)
    text += ["", "## How to read the figures", "",
             "A cell gives the median over the visits, their range in parentheses and their number. A difference is the median of LWIE less that of Splash, with a 95% interval in parentheses.",
             "The interval holds that of a bootstrap over processes and then visits, and that of Student's t over the medians of the processes. " + paired_note(found) + "\"What it shows\" names an engine only if the interval leaves zero out. "
             "Everything else is \"no difference shown\", whatever the medians say.",
             "", "## Generation rate", ""]
    text += comparison(main, "tok_s") if main else ["Not measured."]
    text += ["", "The rate divides N − 1 tokens by the time from the first to the last emission, at the client, for both engines.", "", *visits_part(found), "### Noise", ""]
    text += noise(main) if main else ["Not measured."]
    text += [""]
    if not usual:  # LWIE's default replies name no cycles
        text += ["## Cycles", ""]
        for metric in ("tokens_per_cycle", "ms_per_cycle"):
            text += [f"**{METRICS[metric][0]}**", "", *(comparison(main, metric) if main else ["Not measured."]), ""]
        text += ["A cycle is every pass of the target, also one that checks no guess: the change of `scheduler.decode_batches` in Splash and `speculation.cycles` in LWIE.", ""]
    elif work := work_part(found):
        text += ["## Cycles, experts and slots", "", *work, ""]
    text += ["## Latency", ""]
    for metric in ("ttft_s", "request_s"):
        text += [f"**{METRICS[metric][0]}**", "", *(comparison(main, metric) if main else ["Not measured."]), ""]
    if usual:
        text += [f"{equal_length(found['plan']['tokens'])} That holds for {sum(bool(row.get('computed')) for row in found['counted'])} of {len(found['counted'])} replies.", ""]
    text += ["## Prompts by length", "", *deep(depth), ""]
    if depth:
        for metric in ("tok_s", "ttft_s", "request_s") if usual else ("tok_s", "ttft_s", "tokens_per_cycle", "ms_per_cycle"):
            text += [f"**{METRICS[metric][0]}**", "", *comparison(depth, metric), ""]
        if found["first_long"]:
            text += ["**First token of the first long prompt after a load, s**", "", *comparison(found["first_long"], "ttft_s"), "",
                     "Each process begins with this visit. It is what a user gets on the first long prompt, takes longer than the later ones even at a steady clock, and is in no other table.", ""]
        text += second_turns(found) if usual else ["**Where LWIE's first token goes, s**", "", *first_token(found), ""]
    text += ["A long prompt slower than Splash's does not fail the version. The `code` row is the short prompt in the same processes. " + ("LWIE runs with its default settings." if usual else "LWIE runs without prefix reuse. By default its copies of a long prompt's state take the place of up to 117 experts, so these rows can be a little faster than a user sees.") + (" [LWIE as it ships](#lwie-as-it-ships) measures that." if "shipped" in found["plan"]["stages"] else ""), "", "## Memory", "", *memory_table(found), "",
             f"The ceiling is {found['plan']['memory_ceiling_bytes'] / 1e9:.2f} GB and holds for the highest visit. Each figure is the median peak of the visits, with the lowest and the highest and their number. The last column decides nothing.{fresh_note(found)}", "", "## Fidelity", "", *fidelity_part(found["fidelity"], found["work"]), "",
             *(["## LWIE with the file of expert uses", "", *start_part(found), ""] if "start" in found["plan"]["stages"] else []),
             *(["## Replies that repeat the request", "", *repeat_part(found), ""] if "repeat" in found["plan"]["stages"] else []),
             *(["## LWIE as it ships", "", *shipped_part(found), ""] if "shipped" in found["plan"]["stages"] else []),
             *([] if usual else ["## The bets of the design", "", "A bet is \"not measured\" when no run timed it apart. The comparison times all of them together.", "", *bets_table(found["bets"]), ""]), "## Conditions", ""]
    text += conditions(found) if any(not row.get("adopted") for row in found["processes"]) else ["Not recorded."]
    text += steady_part(found)
    text += ["", "No request of the comparison carried a seed" + (", and those of [LWIE as it ships](#lwie-as-it-ships) carry one on purpose" if "shipped" in found["plan"]["stages"] else "") + ". " + ("The check of independent replies compares the texts." if usual else "LWIE reports the one it drew, which [visits.tsv](visits.tsv) lists. Splash draws one for each request and does not report it, so its check compares the texts alone."),
             "", "## Irregular replies", "", *irregular(found), "", "Every visit, counted or not, has a line in [visits.tsv](visits.tsv).", ""]
    return "\n".join(text)


COLUMNS = ("engine", "stage", "process", "round", "series", "prompt", "seed", "prompt_tokens", "cached_tokens", "tokens", "tok_s", "ttft_s", "request_s", "cycles", "experts_read", "prompt_experts_read", "slots", "copied", "peak_footprint_bytes", "wired_peak_bytes", "peak_swap_bytes", "mhz", "gpu_c_max", "finish", "left_out", "computed", "repeated")


def tabulated(rows):
    shown = lambda value: "" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)  # noqa: E731
    return "\n".join(["\t".join(COLUMNS), *("\t".join(shown(row.get(name)) for name in COLUMNS) for row in rows)]) + "\n"


def published(notes):
    """The lines of `processes.jsonl` that name neither the programs nor the folders of the Mac."""
    for note in notes:
        before, testbed, identity = note["before"], note.get("testbed") or {}, note.get("identity")
        yield json.dumps({name: note[name] for name in ("event", "process", "engine", "stage", "after", "wall", "wired_before_bytes", "load_s", "swap_after_bytes", "checked", "reason") if name in note} | {
            "before": {name: before[name] for name in ("free_disk_bytes", "swap_bytes")},
            "testbed": {name: testbed[name] for name in ("waited_s", "rested_s", "gpu_c", "rpm", "rpm_max", "held", "system_w", "energy_mode") if name in testbed},
        } | ({"identity": {name: identity[name] for name in ("lwied_sha256", "module_sha256", "serve_sh_sha256", "verify_rows", "uses_sha256") if name in identity}} if identity else {}))


def options(parser):
    parser.add_argument("out", type=Path, help="folder of a run")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--bets", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True, help="folder that receives report.md with the charts, README.md with all tables, and visits.tsv")
    parser.add_argument("--splash-visits", type=Path, nargs="+", default=[], help="records of Splash from another session, for a dry run")
    parser.add_argument("--about", type=Path, help="Markdown that opens both reports: what was measured, and what a reader has to know first")
    parser.add_argument("--turns", type=Path, help="a run of the second turns alone, which takes the place of those in OUT")
    parser.add_argument("--turns-about", type=Path, help="Markdown beside those second turns: why they were repeated")
    parser.add_argument("--title", default="LWIE and Splash on Qwen4-35B-A3B, Apple M5 Pro")
    parser.add_argument("--lwie-version", help="the version of LWIE that ran, for the legends of the charts")
    parser.set_defaults(action=report)


def report(args):
    rows, processes = read(args.out, args.splash_visits)
    if args.turns:
        rows, processes = joined_turns(args, rows, processes)
    record = args.out / "fidelity.json"
    found = reduce(rows, processes, json.loads(args.plan.read_text()), json.loads(record.read_text()) if record.exists() else None, json.loads(args.bets.read_text()), extension(args.out), lines(args.out / CYCLES) if (args.out / CYCLES).exists() else ())
    if args.turns:
        found["turns"] = args.turns_about.read_text(encoding="utf-8").strip() if args.turns_about else "**The second turns come from a run of their own**, with both engines. Those of the series stay in [all tables](README.md)."
    warning = "Dry run. Splash's visits come from another session, so no figure here is a result." if args.splash_visits else None
    about = args.about.read_text(encoding="utf-8").strip() if args.about else None
    args.to.mkdir(parents=True, exist_ok=True)
    (args.to / "README.md").write_text(write(found, args.title, warning, about), encoding="utf-8")
    (args.to / "visits.tsv").write_text(tabulated(rows), encoding="utf-8")
    if (args.out / "processes.jsonl").exists():
        (args.to / "processes.jsonl").write_text("".join(f"{line}\n" for out in (args.out, args.turns) if out for line in published(lines(out / "processes.jsonl"))), encoding="utf-8")
    for goal, (mark, notes) in found["goals"].items():
        print(f"{goal}: {MARK[mark]}. {'; '.join(notes)}")
    print(f"The version: {MARK[found['result']]}")
    from tools import versus_charts  # It needs matplotlib, which the runs do not

    gaps, lost = versus_charts.make(found, args.title, args.to, about, args.lwie_version)
    for words, own in (("No chart, because a point is missing", gaps), ("LWIE's median is worse here. If it is measured again, then with every point of its stage", lost)):
        print(*(f"{words}: {one}" for one in own), sep="\n")
    return {True: 0, False: 1, None: 2}[found["result"]]

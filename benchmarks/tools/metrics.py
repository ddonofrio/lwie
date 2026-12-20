"""Arithmetic over raw trial clocks. Each rate has exactly one denominator."""

from fractions import Fraction
from statistics import median

NS = 1_000_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integrate(trace, start, end):
    """Trapezoids over linear interpolation at exact boundaries, mW ns to µJ."""
    require(
        len(trace) >= 2 and trace[0][0] <= start < end <= trace[-1][0], "Trace coverage"
    )
    area = Fraction(0)
    for (a, p), (b, q) in zip(trace, trace[1:]):
        require(b > a and min(p, q) >= 0, "Power sample order")
        lo, hi = max(a, start), min(b, end)
        if hi > lo:
            slope = Fraction(q - p, b - a)
            area += (2 * p + (lo + hi - 2 * a) * slope) * (hi - lo) / 2
    return round(area / 1_000_000)


def mtp_totals(steps, depth, budget=None):
    """Check each proposal against the output slots left after the anchor."""
    if budget is None:
        budget = sum(s["accepted"] + s["fallback"] + s["bonus"] for s in steps)
    for step in steps:
        require(
            0 < step["depth"] <= depth and step["proposed"] == step["depth"],
            "Draft depth",
        )
        require(
            step["accepted"] + step["rejected"] == step["proposed"], "Draft balance"
        )
        require(step["depth"] == min(depth, budget), "Draft depth for remaining budget")
        bonus, correction = step["bonus"], step["fallback"]
        require(
            bonus in (0, 1)
            and correction in (0, 1)
            and (not bonus or step["rejected"] == 0)
            and (not correction or step["rejected"] > 0),
            "Target correction or bonus",
        )
        budget -= step["accepted"] + bonus + correction
        require(budget >= 0, "Draft output budget")
    mapping = {
        "draft_tokens_proposed": "proposed",
        "draft_tokens_accepted": "accepted",
        "draft_tokens_rejected": "rejected",
        "bonus_tokens": "bonus",
        "fallback_tokens": "fallback",
        "draft_time_ns": "draft_ns",
        "verification_time_ns": "verify_ns",
    }
    totals = {k: sum(s[field] for s in steps) for k, field in mapping.items()}
    n = totals["draft_tokens_proposed"]
    accepted = totals["draft_tokens_accepted"]
    return dict(
        **totals,
        verification_steps=len(steps),
        accepted_per_verification=accepted / len(steps) if steps else None,
        acceptance_fraction=accepted / n if n else None,
    )


def compare(baseline, candidate, rate=False):
    if rate:
        baseline, candidate = candidate, baseline
    if not baseline or not candidate:
        return dict(speedup=None, speed_gain_pct=None, time_reduction_pct=None)
    return dict(
        speedup=baseline / candidate,
        speed_gain_pct=100 * (baseline - candidate) / candidate,
        time_reduction_pct=100 * (baseline - candidate) / baseline,
    )


def windows(row):
    # The common start precedes native reset. The first token can include queue time.
    start, end = row["batch_start_ns"], row["batch_end_ns"]
    req = row["requests"]
    require(
        start < end and len(req) == row["actual_concurrency"] and len(req) > 0,
        "Batch extent",
    )
    require(len({x["request_id"] for x in req}) == len(req), "Duplicate request ID")
    for x in req:
        require(x["clock_id"] == row["clock_id"], "Incompatible clocks")
        t = x["token_times_ns"]
        require(
            t
            and len(t) == x["actual_output"]
            and t[0] == x["first_token_ns"]
            and t[-1] == x["last_token_ns"],
            "Emission count or boundary",
        )
        require(
            start <= x["arrival_ns"] <= t[0] <= t[-1] <= x["delivery_end_ns"] <= end
            and all(i <= j for i, j in zip(t, t[1:])),
            "Event order",
        )
        a, b = x["prefill_start_ns"], x["prefill_end_ns"]
        require(
            (a is None and b is None)
            or (a is not None and b is not None and x["arrival_ns"] <= a < b <= t[0]),
            "Prefill order",
        )
        require(
            x["actual_input"] <= x["occupied_at_first"] <= x["context_capacity"],
            "Context occupancy",
        )
        require(
            x["actual_input"] + x["actual_output"] - 1 <= x["context_capacity"],
            "Capacity",
        )
    require(
        max(x["arrival_ns"] for x in req) < min(x["delivery_end_ns"] for x in req),
        "Requests must overlap",
    )
    if row["reset_ns"] is not None:
        require(
            0 <= row["reset_ns"] <= min(x["first_token_ns"] for x in req) - start,
            "Reset interval",
        )
        if row["visit"] == "first":
            require(row["reset_ns"] == 0, "Reset belongs to the second visit")
    output = {"full": [start, end], "prefill": None, "generation": None}
    if all(x["prefill_start_ns"] is not None for x in req):
        require(
            max(x["prefill_start_ns"] for x in req)
            < min(x["delivery_end_ns"] for x in req),
            "Active work must overlap",
        )
        output["prefill"] = [
            min(x["prefill_start_ns"] for x in req),
            max(x["prefill_end_ns"] for x in req),
        ]
    if all(x["actual_output"] >= 2 for x in req):
        if len(req) > 1:
            require(
                max(x["first_token_ns"] for x in req)
                < min(x["last_token_ns"] for x in req),
                "Generation must overlap",
            )
        output["generation"] = [
            min(x["first_token_ns"] for x in req),
            max(x["last_token_ns"] for x in req),
        ]
    return output


def derive(row):
    phase = windows(row)
    req = row["requests"]
    all_inputs = sum(x["actual_input"] for x in req)
    intervals = sum(x["actual_output"] - 1 for x in req)

    def duration(k):
        return phase[k][1] - phase[k][0] if phase[k] else None

    wall = duration("full")
    gen = duration("generation")
    pre = duration("prefill")
    ttft = max(x["first_token_ns"] for x in req) - row["batch_start_ns"]
    first_gap = (
        median(x["token_times_ns"][1] - x["first_token_ns"] for x in req)
        if gen
        else None
    )
    complete = (
        len(req) == row["requested_concurrency"]
        and row.get("status", "completed") == "completed"
    )
    cached = any(x["cache_hits"] for x in req)
    speed = intervals * NS / gen if gen else None
    power = row["energy"].get("generation") or {}
    energy = power.get("energy_uj")
    comparable = (
        power.get("measurement_scope") == "system"
        and power.get("basis") == "gross"
        and power.get("method") in ("integrated", "counter")
        and [power.get("start_ns"), power.get("end_ns")] == phase["generation"]
    )
    peak = row["memory"]["generation_peak_bytes"]
    steps = [s for x in req for s in x.get("mtp", {}).get("steps", [])]
    accepted = sum(s["accepted"] for s in steps)
    drafts = sum(s["proposed"] for s in steps)
    mtp = row["mtp_enabled"]
    values = dict(
        total_ns=wall,
        ttft_ns=ttft,
        prefill_ns=pre,
        generation_ns=gen,
        first_interval_ns=first_gap,
        prefill_tps=all_inputs * NS / pre if pre and not cached else None,
        through_first_tps=all_inputs * NS / ttft if ttft else None,
        generation_tps=speed,
        per_token_ns=gen / intervals if gen and intervals else None,
        requests_hour=len(req) * 3600 * NS / wall,
        tokens_per_gib=speed * (2**30) / peak if speed and peak else None,
        tokens_per_joule=intervals * 1_000_000 / energy
        if comparable and gen and energy and energy > 0
        else None,
        accepted_per_verification=accepted / len(steps) if mtp and steps else None,
        acceptance_fraction=accepted / drafts if mtp and drafts else None,
    )
    if not complete:
        return dict.fromkeys(values)
    return values

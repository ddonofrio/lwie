"""Check stock parallel measurements without launching an adapter or model."""

import argparse
import json
from pathlib import Path

from benchmarks.tools.metrics import mtp_totals, require, windows


MATRIX = {
    (50_000, 51_200): (1, 2),
    (10_000, 12_288): (1, 2, 4, 8),
}


def check_inputs(job):
    size, capacity = job["input_tokens"], job["context_capacity"]
    lanes = job["concurrency"]
    require(lanes in MATRIX.get((size, capacity), ()), "Parallel workload matrix")
    require(job["output_tokens"] == 1024, "Parallel output budget")
    files = job["input_files"]
    require(len(files) == lanes, "Input file count")
    inputs = []
    for path in files:
        ids = json.loads(Path(path).read_text())
        require(
            isinstance(ids, list) and len(ids) == size
            and all(type(token) is int and token >= 0 for token in ids),
            "Exact input token IDs",
        )
        inputs.append(tuple(ids))
    require(len(set(inputs)) == lanes, "Independent lane token IDs")


def read_trace(raw, visit, count, mtp):
    start, end = raw["batch_start_ns"], raw["batch_end_ns"]
    reset_ns = raw["reset_ns"]
    trace = raw["observed"]["dispatch"]["parallel_batches"]
    is_reset = visit == "reset"
    if is_reset:
        require(reset_ns > 0 and raw["load_ns"] is None, "Charge native reset only")
        require(trace and trace[0] == ["reset", start, start + reset_ns, []],
                "Missing native reset event")
        trace = trace[1:]
    else:
        require(reset_ns == 0 and raw["load_ns"] > 0, "First visit must report load")
    prompt, generation = [], []
    previous_end = start + reset_ns
    for phase, lo, hi, rows in trace:
        require(previous_end <= lo < hi <= end, "Native batch clock order")
        previous_end = hi
        members = dict(rows)
        require(
            members and len(members) == len(rows)
            and all(type(i) is int and 0 <= i < count and type(n) is int and n > 0
                    for i, n in rows),
            "Native batch lane membership",
        )
        if phase == "prompt":
            require(not generation, "Prefill after generation")
            prompt.append((lo, hi, members))
        else:
            require(phase in ({"draft", "verify"} if mtp else {"decode"}),
                    "Native generation phase")
            generation.append((phase, lo, hi, members))
    require(any(len(rows) == count for _, _, rows in prompt), "No batched prefill")
    require(any(len(rows) == count for _, _, _, rows in generation), "No batched generation")
    if mtp:
        require(len(generation) % 2 == 0, "Unpaired draft/verify events")
        for draft, verify in zip(generation[::2], generation[1::2]):
            require(
                draft[0] == "draft" and verify[0] == "verify"
                and {i: n + 1 for i, n in draft[3].items()} == verify[3],
                "Draft/verify lane and anchor rows",
            )
    return prompt, generation


def check_lane(job, request, output, prompt, generation, lane, mtp):
    size, budget = job["input_tokens"], job["output_tokens"]
    times = request["token_times_ns"]
    require(
        request["actual_input"] == request["occupied_at_first"] == size
        and request["context_capacity"] == job["context_capacity"] and request["cache_hits"] == 0,
        "Lane context, prompt occupancy or cache",
    )
    require(
        request["actual_output"] == len(times) == len(output["ids"]) == budget
        and all(type(token) is int and token >= 0 for token in output["ids"]),
        "Effective per-lane output count",
    )
    bytes.fromhex(output["bytes_hex"])
    intervals = [(lo, hi, rows[lane]) for lo, hi, rows in prompt if lane in rows]
    require(sum(n for _, _, n in intervals) == size, "Native prompt lane coverage")
    require(
        request["prefill_start_ns"] <= intervals[0][0]
        and intervals[-1][1] <= request["prefill_end_ns"] <= times[0],
        "Native prefill clock alignment",
    )
    steps = request.get("mtp_steps", [])
    work = [(phase, lo, hi, rows[lane]) for phase, lo, hi, rows in generation if lane in rows]
    if not mtp:
        require(not steps, "Draft counters in the off arm")
        require(len(work) == budget - 1 and all(n == 1 for _, _, _, n in work),
                "Native decode lane coverage")
        for (_, _, hi, _), token_time in zip(work, times[1:]):
            require(hi <= token_time, "Token delivered before native decode")
        return

    mtp_totals(steps, 4, budget - 1)
    require(len(work) == 2 * len(steps) and steps, "Native verification lane coverage")
    emitted = 1
    for step, draft, verify in zip(steps, work[::2], work[1::2]):
        require(0 <= step["accepted"] <= step["depth"], "Invalid accepted draft count")
        require(
            step["depth"] == draft[3] and step["draft_ns"] == draft[2] - draft[1],
            "Lane draft event and counter disagree",
        )
        require(
            step["verify_ns"] == verify[2] - verify[1],
            "Lane native verification time disagrees",
        )
        require(
            step["fallback"] == int(step["rejected"] > 0)
            and step["bonus"] == int(step["rejected"] == 0 and step["accepted"] < budget - emitted),
            "Missing target correction or bonus",
        )
        n = step["accepted"] + step["fallback"] + step["bonus"]
        require(n > 0 and verify[2] <= times[emitted], "Token delivered before native verification")
        emitted += n
    require(emitted == budget, "Effective draft and target emissions")


def check_visit(job, raw, visit):
    count, mtp = job["concurrency"], job["mtp"]
    observed = raw["observed"]
    require(raw["visit"] == visit and raw["mtp_enabled"] is mtp, "Visit or MTP arm")
    require(observed["clock"] == "CLOCK_MONOTONIC" and raw["clock_origin"] == "host monotonic",
            "Native clock source")
    require(observed["decoding"] == job["decoding"] == "greedy", "Greedy target sampler")
    require(
        observed["draft_depth"] == job["draft_depth"] == (4 if mtp else 0)
        and observed["draft_model"] == job["draft_model"],
        "Effective draft depth or weight identity",
    )
    require(observed["configuration"]["lookup"] is False
            and observed["configuration"]["prefix_reuse"] is False, "Lookup or prefix reuse")
    require(observed["dispatch"]["sequences"] == count, "Native sequence count")
    requests, outputs = raw["requests"], raw["outputs"]
    require(len(requests) == len(outputs) == count, "Missing lane output")
    windows(dict(raw, actual_concurrency=count, clock_id=observed["clock"],
                 requests=[dict(r, clock_id=observed["clock"]) for r in requests]))
    prompt, generation = read_trace(raw, visit, count, mtp)
    for lane, (request, output) in enumerate(zip(requests, outputs)):
        require(request["request_id"] == f"r{lane}", "Lane identity or order")
        check_lane(job, request, output, prompt, generation, lane, mtp)


def check_pair(off_job, off_rows, mtp_job, mtp_rows):
    modes = {"mtp", "draft_depth", "draft_model", "libraries"}
    require(not off_job["mtp"] and mtp_job["mtp"], "Expected off then MTP pair")
    require(
        {k: v for k, v in off_job.items() if k not in modes}
        == {k: v for k, v in mtp_job.items() if k not in modes},
        "Paired workload or effective configuration differs",
    )
    require(len(off_rows) == len(mtp_rows) == 2, "Expected first and reset visits")
    for job, rows in ((off_job, off_rows), (mtp_job, mtp_rows)):
        for row, visit in zip(rows, ("first", "reset")):
            check_visit(job, row, visit)
        require(rows[0]["batch_end_ns"] <= rows[1]["batch_start_ns"], "Visit clock order")
    reference = off_rows[0]["outputs"]
    for row in [off_rows[1], *mtp_rows]:
        require(row["outputs"] == reference, "Lane outputs differ in token IDs or bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("off_job", "off_jsonl", "mtp_job", "mtp_jsonl"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    off = json.loads(args.off_job.read_text())
    mtp = json.loads(args.mtp_job.read_text())
    check_inputs(off)
    check_pair(off, [json.loads(line) for line in args.off_jsonl.read_text().splitlines()],
               mtp, [json.loads(line) for line in args.mtp_jsonl.read_text().splitlines()])
    print("Both arms and visits match for all lanes")


if __name__ == "__main__":
    main()

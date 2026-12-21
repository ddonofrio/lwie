"""Model-free tests for the stock parallel observation contract."""

import copy
import unittest

from check_parallel import check_pair, check_visit


def observations(mtp):
    start, end = 10, 128
    prompt = ["prompt", 25, 30, [[0, 3], [1, 3]]]
    draft = ["draft", 40, 45, [[0, 4], [1, 4]]]
    verify = ["verify", 45, 50, [[0, 5], [1, 5]]]
    tail = ["draft", 60, 65, [[0, 1], [1, 3]]]
    tail_verify = ["verify", 65, 70, [[0, 2], [1, 4]]]
    batches = [prompt, draft, verify, tail, tail_verify] if mtp else [
        prompt,
        *[["decode", t, t + 5, [[0, 1], [1, 1]]] for t in (40, 60, 80, 90, 100, 110)],
    ]
    requests, outputs = [], []
    steps = [
        dict(depth=4, proposed=4, accepted=4, rejected=0, fallback=0, bonus=1,
             draft_ns=5, verify_ns=5),
        dict(depth=1, proposed=1, accepted=0, rejected=1, fallback=1, bonus=0,
             draft_ns=5, verify_ns=5),
    ]
    for lane in range(2):
        times = ([35, 51, 52, 53, 54, 55, 71] if mtp else [35, 46, 66, 86, 96, 106, 116])
        lane_steps = copy.deepcopy(steps)
        if mtp and lane == 1:
            times = [35, 51, 52, 53, 71, 72, 73]
            lane_steps[0].update(accepted=2, rejected=2, bonus=0, fallback=1)
            lane_steps[1].update(depth=3, proposed=3, accepted=3, rejected=0, fallback=0)
        times = [t + lane for t in times]
        request = dict(
            request_id=f"r{lane}", arrival_ns=start, delivery_end_ns=times[-1] + 1,
            prefill_start_ns=25, prefill_end_ns=30,
            first_token_ns=times[0], last_token_ns=times[-1], token_times_ns=times,
            actual_input=3, actual_output=7, context_capacity=16,
            occupied_at_first=3, cache_hits=0,
        )
        if mtp:
            request["mtp_steps"] = lane_steps
        requests.append(request)
        outputs.append(dict(ids=[1 + lane] * 7, bytes_hex=f"0{1 + lane}"))
    first = dict(
        visit="first", batch_start_ns=start, batch_end_ns=end, reset_ns=0, load_ns=8,
        clock_origin="host monotonic", mtp_enabled=mtp, requests=requests, outputs=outputs,
        observed=dict(
            clock="CLOCK_MONOTONIC", decoding="greedy",
            draft_depth=4 if mtp else 0,
            draft_model={"sha256": "fixture"} if mtp else None,
            configuration=dict(lookup=False, prefix_reuse=False),
            dispatch=dict(sequences=2, parallel_batches=batches),
        ),
    )
    reset = copy.deepcopy(first)
    reset.update(visit="reset", batch_start_ns=200, batch_end_ns=318, reset_ns=5, load_ns=None)
    reset["observed"]["dispatch"]["parallel_batches"].insert(0, ["reset", 200, 205, []])
    for request in reset["requests"]:
        for key in ("arrival_ns", "delivery_end_ns", "prefill_start_ns", "prefill_end_ns",
                    "first_token_ns", "last_token_ns"):
            request[key] += 190
        request["token_times_ns"] = [t + 190 for t in request["token_times_ns"]]
    for event in reset["observed"]["dispatch"]["parallel_batches"][1:]:
        event[1] += 190
        event[2] += 190
    return [first, reset]


def case(mtp):
    return dict(concurrency=2, input_tokens=3, output_tokens=7, context_capacity=16,
                mtp=mtp, draft_depth=4 if mtp else 0, decoding="greedy",
                draft_model={"sha256": "fixture"} if mtp else None)


class ParallelObservations(unittest.TestCase):
    def test_complete_native_visits_and_matching_outputs(self):
        check_pair(case(False), observations(False), case(True), observations(True))

    def test_rejects_serial_calls_even_when_reported_lifetimes_overlap(self):
        first, _ = observations(False)
        trace = first["observed"]["dispatch"]["parallel_batches"]
        trace[:] = [trace[0], *[part for phase, lo, hi, _ in trace[1:]
                               for part in ([phase, lo, lo + 1, [[0, 1]]],
                                            [phase, lo + 1, hi, [[1, 1]]])]]
        with self.assertRaisesRegex(ValueError, "batched generation"):
            check_visit(case(False), first, "first")

    def test_rejects_full_step_in_final_tail(self):
        first, _ = observations(True)
        first["requests"][1]["mtp_steps"][-1].update(depth=4, proposed=4, rejected=1)
        with self.assertRaisesRegex(ValueError, "remaining budget"):
            check_visit(case(True), first, "first")

    def test_rejects_wrong_lane_outputs(self):
        on = observations(True)
        on[0]["outputs"].reverse()
        with self.assertRaisesRegex(ValueError, "outputs differ"):
            check_pair(case(False), observations(False), case(True), on)

    def test_rejects_fabricated_draft_counter(self):
        first, _ = observations(True)
        first["requests"][1]["mtp_steps"][0]["draft_ns"] += 1
        with self.assertRaisesRegex(ValueError, "draft event"):
            check_visit(case(True), first, "first")

    def test_rejects_missing_reset(self):
        _, reset = observations(False)
        reset["observed"]["dispatch"]["parallel_batches"].pop(0)
        with self.assertRaisesRegex(ValueError, "native reset"):
            check_visit(case(False), reset, "reset")

    def test_rejects_token_clock_before_native_verification_finishes(self):
        first, _ = observations(True)
        first["requests"][0]["token_times_ns"][1] = 49
        with self.assertRaisesRegex(ValueError, "native verification"):
            check_visit(case(True), first, "first")


if __name__ == "__main__":
    unittest.main()

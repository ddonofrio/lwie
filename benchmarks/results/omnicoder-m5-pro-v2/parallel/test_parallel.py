"""Offline gates for the matched parallel experiments."""

import unittest
from copy import deepcopy

from shapes import (
    PAIR, SCALE, ARMS, admit, cases_for, verify_batch, check_schedule,
)


class Matrix(unittest.TestCase):
    def test_exact_frozen_cells(self):
        for shape, counts, length, capacity in (
            (PAIR, [1, 2], 50000, 51200),
            (SCALE, [1, 2, 4, 8], 10000, 12288),
        ):
            cases = cases_for(shape)
            self.assertEqual([x["concurrency"] for x in cases], counts)
            self.assertEqual(shape.capacity, capacity)
            self.assertEqual(len(set(ARMS)), 4)
            for x in cases:
                self.assertEqual(x["input_tokens"], length)
                self.assertEqual(x["output_tokens"], 1024)
                self.assertEqual(x["context_capacity"], capacity)
                self.assertEqual(list(x["arms"]), list(ARMS))
                self.assertGreaterEqual(capacity, length + 1024)
            check_schedule(shape, cases)
            for mutation in (
                cases[:-1], cases + [cases[-1]],
                [dict(cases[0], context_capacity=131072), *cases[1:]],
                [dict(cases[0], arms=list(ARMS)[:-1]), *cases[1:]],
                [dict(cases[0], input_tokens=49999), *cases[1:]],
            ):
                with self.assertRaises(ValueError):
                    check_schedule(shape, mutation)

    def test_size_scales_with_the_per_lane_context(self):
        for shape in (PAIR, SCALE):
            n = shape.counts[-1]
            budget = 17789288448
            proven = admit(shape, budget)
            self.assertEqual(proven["admitted"], list(shape.counts))
            need = proven["required"][str(n)]
            self.assertLessEqual(need, budget)
            self.assertNotIn(n, admit(shape, need - 1)["admitted"])
            self.assertIn(n, admit(shape, need)["admitted"])

    def test_all_lanes_real_and_overlapping(self):
        rows = [dict(request_id=f"r{i}", arrival_ns=10, prefill_start_ns=11+i,
                     prefill_end_ns=12+i, first_token_ns=20+i, last_token_ns=6000+i,
                     token_times_ns=[20+i+5*j for j in range(1023)]+[6000+i],
                     actual_input=50000, actual_output=1024, context_capacity=51200,
                     cache_hits=0) for i in range(2)]
        verify_batch(PAIR, 2, rows, False)
        for changes in (dict(request_id="r0"), dict(first_token_ns=6001),
                        dict(context_capacity=131072), dict(actual_input=10000),
                        dict(actual_output=1023), dict(cache_hits=1),
                        dict(arrival_ns=11), dict(token_times_ns=[20,6000])):
            with self.assertRaises(ValueError):
                verify_batch(PAIR, 2, [rows[0], dict(rows[1], **changes)], False)
        with self.assertRaises(ValueError):
            verify_batch(PAIR, 2, rows[:1], False)
        with self.assertRaises(ValueError):
            verify_batch(PAIR, 2, rows, True)
        serial = deepcopy(rows)
        serial[1].update(first_token_ns=6101, last_token_ns=11216,
                         token_times_ns=[6101+5*j for j in range(1024)])
        with self.assertRaises(ValueError):
            verify_batch(PAIR, 2, serial, False)


if __name__ == "__main__":
    unittest.main()

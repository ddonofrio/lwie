"""Offline checks for the two-sequence qualification protocol."""

import unittest
from pathlib import Path
from unittest.mock import patch

import qualify_pairs as q
from campaign import CURRENT
from tools.validate import digest


class PairedQualification(unittest.TestCase):
    def test_candidate_and_source_pins(self):
        names = ("paired.rs", "qualify_pairs.py", "inputs.py")
        sources = {n: digest(Path(__file__).with_name(n)) for n in names}
        pins = {"candidate": CURRENT, "sources": sources}
        q.check_source_pins(pins)
        with self.assertRaisesRegex(ValueError, "revision"):
            q.check_source_pins(pins | {"candidate": "0" * 40})
        for name in names:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "source"):
                q.check_source_pins(pins | {"sources": sources | {name: "0" * 64}})

    def test_control_block_then_warmups_then_mirrored_rounds(self):
        plan = q.schedule()
        self.assertEqual(len(plan), 44)
        self.assertEqual("".join(e["label"] for e in plan[:8]), "ABBABAAB")
        self.assertEqual({e["arm"] for e in plan[:8]}, {"plain"})
        self.assertEqual([e["arm"] for e in plan[8:12]], list(q.ARMS))
        orders = [
            [e["arm"] for e in plan if e["phase"] == "measure" and e["round"] == i]
            for i in range(1, 9)
        ]
        for order in orders:
            self.assertCountEqual(order, q.ARMS)
        self.assertEqual(orders[4:], [x[::-1] for x in orders[:4]])

    def test_controls_start_with_clean_environment(self):
        with patch.dict("os.environ", {q.CACHE: "1", q.SCREEN: "0", "LWIE_OTHER": "1"}):
            self.assertEqual(q.environment("plain")[q.CACHE], "0")
            self.assertEqual(q.environment("plain")[q.SCREEN], "0")
            self.assertNotIn(q.CACHE, q.environment("cache"))
            self.assertEqual(q.environment("cache")[q.SCREEN], "0")
            self.assertNotIn(q.SCREEN, q.environment("screen"))
            self.assertEqual(q.environment("screen")[q.CACHE], "0")
            self.assertFalse(
                any(k.startswith("LWIE_") for k in q.environment("default"))
            )

    def test_projection_replay_counts_paired_hits_and_duplicate_ids(self):
        # The final output of each lane is delivered and never projected.
        self.assertEqual(q.cache_counts([[1, 2, 1, 1, 99], [1, 1, 2, 1, 88]]), (2, 2))
        self.assertEqual(q.cache_counts([[1, 1, 1], [1, 1, 1]]), (1, 1))

    def test_exact_lane_replay_and_stopping(self):
        ids = [list(range(q.OUTPUT)), list(range(1, q.OUTPUT + 1))]
        q.check_ids(ids, ids)
        for replacement in (ids[1][:-1], [248046] + ids[1][1:], ids[0]):
            with self.assertRaises(ValueError):
                q.check_ids([ids[0], replacement], ids)

    def test_explicit_counters_and_silent_fallback(self):
        ids = [[9] * q.OUTPUT, [11] * q.OUTPUT]
        raw = {
            "first_projection_cache": True,
            "five_bit_vocabulary": True,
            "paired_steps": q.OUTPUT - 1,
            "cache_restores": q.OUTPUT - 2,
            "cache_saves": 1,
            "filtered_passes": q.OUTPUT - 1,
            "ids": ids,
        }
        q.check_route("default", raw)
        for field in (
            "cache_restores",
            "cache_saves",
            "filtered_passes",
            "first_projection_cache",
            "five_bit_vocabulary",
        ):
            with self.assertRaises(ValueError):
                q.check_route("default", raw | {field: 0})
        with self.assertRaises(ValueError):
            q.check_route("plain", raw)

    def test_calibration_stops_at_predeclared_limit(self):
        with self.assertRaisesRegex(ValueError, "A/A"):
            q.check_range([0] * 7 + [q.BUDGET + 1], "first", "decode_ns")
        self.assertEqual(
            q.check_range([0] * 7 + [q.BUDGET], "first", "decode_ns"), q.BUDGET
        )


if __name__ == "__main__":
    unittest.main()

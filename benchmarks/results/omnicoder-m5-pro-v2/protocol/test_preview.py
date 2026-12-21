"""Run offline against the original pilot with test_preview.py WORK."""

import sys
import unittest
from pathlib import Path

from preview import load_pilot, points, verify
from tools.validate import lines


class Pilot(unittest.TestCase):
    work = None

    @classmethod
    def setUpClass(cls):
        if cls.work is None:
            raise unittest.SkipTest("Run test_preview.py WORK with the completed pilot")
        cls.bundle, cls.rows = load_pilot(cls.work)
        cls.raw = {}
        for first in cls.rows[::2]:
            path = cls.bundle.directory(first) / "stdout.jsonl"
            for record in lines(path):
                cls.raw[first["trial_id"], record["visit"]] = record

    def test_100k_dispatch(self):
        rows = [r for r in self.rows if r["phase"] == "default-check"]
        self.assertEqual(len(rows), 4)
        for visit in ("first", "reset"):
            automatic, explicit = [r for r in rows if r["visit"] == visit]
            for row, selection in ((automatic, "automatic"), (explicit, "explicit")):
                self.assertEqual(row["engine"], "lwie")
                self.assertEqual(row["observed"]["selection"], selection)
                self.assertEqual(row["requests"][0]["actual_input"], 100_000)
            for field in ("settings", "dispatch", "module"):
                self.assertEqual(
                    automatic["observed"][field], explicit["observed"][field]
                )

    def test_two_visits_per_arm(self):
        data = points(self.bundle, self.rows)
        self.assertEqual(len(data), 8)
        self.assertEqual(
            {(p["engine"], p["visit"]) for p in data},
            {
                (a, v)
                for a in ("llama", "lwie", "llama-mtp", "lwie-mtp")
                for v in ("first", "reset")
            },
        )
        by_id = {r["run_id"]: r for r in self.rows if r["phase"] == "warmup"}
        self.assertEqual({p["run_id"] for p in data}, set(by_id))
        for point in data:
            source = by_id[point["run_id"]]
            self.assertEqual(
                (point["engine"], point["visit"]), (source["engine"], source["visit"])
            )
            row = self.raw[source["trial_id"], source["visit"]]
            request = row["requests"][0]
            self.assertEqual(request["actual_input"], 10_000)
            self.assertEqual(request["actual_output"], 1_024)
            self.assertEqual(point["generation_intervals"], 1_023)
            duration = request["token_times_ns"][-1] - request["token_times_ns"][0]
            self.assertAlmostEqual(point["generation_tps"], 1_023 * 1e9 / duration)
            self.assertEqual(
                point["loaded_seconds"],
                (row["batch_end_ns"] - row["batch_start_ns"]) / 1e9,
            )

    def test_draft_accounting(self):
        for row in self.rows:
            enabled = row["engine"].endswith("-mtp")
            self.assertEqual(row["mtp_enabled"], enabled)
            raw = self.raw[row["trial_id"], row["visit"]]
            mtp = row["requests"][0]["mtp"]
            self.assertEqual(mtp["steps"], raw["requests"][0].get("mtp_steps", []))
            remaining = 1023 if enabled else 0
            for step in mtp["steps"]:
                self.assertEqual(step["proposed"], min(4, remaining))
                remaining -= step["accepted"] + step["fallback"] + step["bonus"]
            self.assertEqual(remaining, 0)

    def test_reference_replay(self):
        for row in self.rows:
            reference = self.bundle.refs[row["case_id"], 0]
            observed = self.raw[row["trial_id"], row["visit"]]
            self.assertEqual(observed["outputs"], [reference])

    def test_duplicate_arm(self):
        with self.assertRaises(ValueError):
            verify(self.bundle, self.rows[:-2] + self.rows[-4:-2])

    def test_partial_pilot_stays_unpublished(self):
        for index in range(len(self.rows)):
            with self.assertRaises(ValueError):
                verify(self.bundle, self.rows[:index] + self.rows[index + 1 :])


if __name__ == "__main__":
    Pilot.work = Path(sys.argv.pop(1))
    unittest.main()

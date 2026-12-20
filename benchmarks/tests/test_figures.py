import csv
import tempfile
import unittest
from pathlib import Path

from tools.aggregate import aggregate
from tools.fixture import generate
from tools.plot import plot
from tools.validate import Bundle, read


class Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name) / "offline-v1"
        generate(cls.root)
        cls.b = Bundle(cls.root)
        cls.data = aggregate(cls.b)

    def test_synthetic_requires_explicit_opt_in(self):
        with self.assertRaises(ValueError):
            plot([(self.b, self.data)], self.root / "public")

    def test_eleven_figures(self):
        root = self.root / "figures"
        plot([(self.b, self.data)], root, synthetic=True)
        for visit in ["first", "reset"]:
            folder = next(root.glob(visit + "-*"))
            self.assertEqual(len(list(folder.glob("*.svg"))), 11)
            self.assertEqual(len(list(folder.glob("*.png"))), 11)
            self.assertEqual(len(list(folder.glob("*.csv"))), 11)
            self.assertIn("SYNTHETIC", next(folder.glob("01-*.svg")).read_text())

            def points(n):
                with next(folder.glob(f"{n:02}-*.csv")).open() as f:
                    return list(csv.DictReader(f))

            for n in range(1, 12):
                self.assertTrue(
                    all(x["run_ids"] and x["manifest_sha256"] for x in points(n))
                )
            self.assertEqual(
                [x["revision"][:7] for x in points(11) if x["metric"] == "prefill_tps"],
                ["2222222", "3333333"],
            )
            line = next(x for x in points(1) if x["arm"] == "lwie")
            self.assertAlmostEqual(float(line["value"]), 1250)
            self.assertEqual(
                {x["label"] for x in points(10)}, {"llama.cpp · MTP", "LWIE · MTP"}
            )
            self.assertIn("20K", str(read(next(folder.glob("01-*.missing.json")))))
            self.assertGreater(
                float(next(x for x in points(3) if x["arm"] == "lwie")["value"]), 1
            )

    def test_isolated_control_is_a_gap(self):
        from tools.plot import points

        rows = [
            (self.b, r)
            for r in self.data["results"]
            if r["visit"] == "reset" and r["engine"] == "llama"
        ]
        values, gaps, labels = points(rows, self.b.figures["figures"][0], "standard")
        self.assertFalse(values)
        self.assertTrue(any("control" in g["reason"] for g in gaps))

    def test_history_splits_changed_input_or_protocol(self):
        import copy

        from tools.aggregate import cohort
        from tools.plot import group_key

        spec = self.b.figures["figures"][-1]
        r = next(
            r
            for r in self.data["results"]
            if r["case_id"] == self.b.p["history_case"] and r["engine"] == "lwie"
        )
        c = self.b.cases[r["case_id"]]
        other = copy.deepcopy(c)
        other["lanes"][0]["tokens"]["sha256"] = "1" * 64
        self.assertNotEqual(
            group_key(self.b, c, r, spec), group_key(self.b, other, r, spec)
        )
        other["decoding"] = "sampled"
        self.assertNotEqual(cohort(self.b, c, "first"), cohort(self.b, other, "first"))

"""The joined report gives the values that the three studies published."""

import csv
import unittest

import compare


def published(folder, name):
    with (compare.RESULTS / folder / "data/results/figures" / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Joined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = compare.Data()

    def test_omlx_has_the_better_value_of_its_two_limits(self):
        """Every point of oMLX equals the one in the charts of its own report."""
        for metric, name in zip(compare.METRICS, ("generation", "first-token", "request")):
            rows = [r for r in published(compare.SOURCES["omlx"], name) if r["arm"].startswith("omlx-best")]
            self.assertEqual(len(rows), 24)
            for row in rows:
                setting = compare.DRAFTS if row["panel"] == "MTP on" else compare.PLAIN
                case = next(c for c in self.data.lengths() if compare.label_of(c) == f"{row['x']}K")
                self.assertAlmostEqual(self.data.value(compare.OMLX, case, setting, metric)[0], float(row["value"]), places=4)

    def test_lwie_on_qwen35_is_the_newest_version(self):
        self.assertEqual(self.data.ours.summary["version"], max(self.data.llama.summary["version"], self.data.omlx.summary["version"], key=lambda v: tuple(map(int, v.split("-")[0].split(".")))))

    def test_llama_keeps_the_values_of_its_report(self):
        rows = [r for r in published(compare.SOURCES["llama"], "generation") if r["arm"] == "llama-mtp"]
        for row in rows:
            case = next(c for c in self.data.lengths() if compare.label_of(c) == f"{row['x']}K")
            self.assertAlmostEqual(self.data.value(compare.LLAMA, case, compare.DRAFTS, compare.METRICS[0])[0], float(row["value"]), places=4)

    def test_every_engine_has_every_length(self):
        """No line of a chart misses a point, oMLX at 125K with drafts included."""
        for metric in compare.METRICS:
            lines = compare.series(self.data, metric, compare.DRAFTS)
            self.assertEqual(set(lines), {compare.LLAMA, compare.OMLX, compare.LWIE, compare.SPLASH, compare.LWIE4})
            self.assertEqual({len(lines[e]) for e in (compare.LLAMA, compare.OMLX, compare.LWIE)}, {12})
            self.assertEqual({len(lines[e]) for e in (compare.SPLASH, compare.LWIE4)}, {4})

    def test_the_widest_lead_leaves_out_replies_that_repeat_the_request(self):
        for metric in compare.METRICS:
            self.assertNotIn(self.data.widest(metric)[1][0], compare.APART)

    def test_the_report_is_the_one_of_the_published_values(self):
        """report.md and the CSV files in the folder are what the program writes now."""
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            chosen = compare.draw(self.data, Path(folder))
            for path in sorted(Path(folder).glob("*.csv")):
                self.assertEqual(path.read_text(), (compare.STUDY / "figures" / path.name).read_text(), path.name)
        self.assertEqual(compare.report(self.data, chosen), (compare.STUDY / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

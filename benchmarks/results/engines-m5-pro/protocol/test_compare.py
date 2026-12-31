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

    def test_lwie_beside_a_rival_is_the_one_of_that_study(self):
        """Each study times its own request, so LWIE's first token beside llama.cpp is not the one beside oMLX."""
        self.assertEqual(self.data.llama.summary["version"], self.data.omlx.summary["version"])
        first, case = compare.METRICS[1], "sweep-code-100000-x1"
        for rival, study in ((compare.LLAMA, self.data.llama), (compare.OMLX, self.data.omlx)):
            self.assertEqual(self.data.value(compare.LWIE, case, compare.DRAFTS, first, rival), study.stat(case, "lwie-default", "ttft_ns", 1e9))
            rows = [r for r in published(compare.SOURCES["llama" if rival == compare.LLAMA else "omlx"], "generation") if r["arm"] == "lwie-default"]
            self.assertTrue(rows)
            for row in rows:
                found = next(c for c in self.data.lengths() if compare.label_of(c) == f"{row['x']}K")
                self.assertAlmostEqual(self.data.value(compare.LWIE, found, compare.DRAFTS, compare.METRICS[0], rival)[0], float(row["value"]), places=4)
        self.assertNotEqual(self.data.value(compare.LWIE, case, compare.DRAFTS, first, compare.LLAMA), self.data.value(compare.LWIE, case, compare.DRAFTS, first, compare.OMLX))

    def test_llama_keeps_the_values_of_its_report(self):
        rows = [r for r in published(compare.SOURCES["llama"], "generation") if r["arm"] == "llama-mtp"]
        for row in rows:
            case = next(c for c in self.data.lengths() if compare.label_of(c) == f"{row['x']}K")
            self.assertAlmostEqual(self.data.value(compare.LLAMA, case, compare.DRAFTS, compare.METRICS[0])[0], float(row["value"]), places=4)

    def test_a_chart_of_speed_has_each_engine_once(self):
        """One line for each engine, LWIE on Qwen4, and no point of oMLX missing at 125K."""
        for metric in compare.METRICS:
            lines = compare.series(self.data, metric)
            self.assertEqual(list(lines), [compare.LLAMA, compare.OMLX, compare.SPLASH, compare.LWIE4])
            self.assertEqual({len(lines[e]) for e in (compare.LLAMA, compare.OMLX)}, {12})
            self.assertEqual({len(lines[e]) for e in (compare.SPLASH, compare.LWIE4)}, {4})
            self.assertEqual([e for e, _ in compare.four(self.data, metric)], [compare.LLAMA, compare.OMLX, compare.SPLASH, compare.LWIE4])

    def test_the_four_engines_meet_at_one_length(self):
        case, prompt = compare.common(self.data)
        self.assertEqual(int(case.split("-")[2]), compare.NOMINAL[prompt])

    def test_a_time_is_shown_as_a_rate(self):
        """Higher is better: 100,000 tokens in 50 s are 2,000 a second, and a request of 36 s is 100 an hour."""
        self.assertEqual(compare.shown(compare.METRICS[1], (50, 40, 100), 100_000), (2000, 1000, 2500))
        self.assertEqual(compare.shown(compare.METRICS[2], (36, 30, 40), 0), (100, 90, 120))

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

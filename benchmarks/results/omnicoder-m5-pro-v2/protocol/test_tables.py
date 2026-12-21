"""Check that reader tables preserve real gaps, paired intervals and actual counts."""

import unittest

from tables import fields, figure_links


class Tables(unittest.TestCase):
    def test_unavailable_metric_keeps_empty_cells(self):
        item = fields("total_ns", {})
        self.assertIsNone(item["total_ns_median"])
        self.assertIsNone(item["total_ns_low"])
        self.assertIsNone(item["total_ns_high"])

    def test_intervals_and_ranges(self):
        item = fields("x", dict(median=3, minimum=1, maximum=7, ci95=[2, 5]))
        self.assertEqual(list(item.values()), [3, 1, 7, 2, 5])

    def test_blocked_links_resolve_to_coverage(self):
        item = figure_links("first", "09-energy-efficiency", "blocked")
        self.assertIn(".missing.json", item)
        self.assertIn(".csv", item)
        self.assertNotIn(".png", item)
        self.assertNotIn(".svg", item)
        for status in ("incomplete", "qualified"):
            value = figure_links("reset", "abc", status)
            self.assertIn("figures/reset/abc.png", value)
            self.assertIn("figures/reset/abc.svg", value)


if __name__ == "__main__":
    unittest.main()

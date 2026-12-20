import unittest

from tools.aggregate import comparison, describe, draws, matched
from tools.metrics import compare


class Analysis(unittest.TestCase):
    def test_same_round_bootstrap(self):
        samples = draws(3, 200, 7)
        self.assertEqual(samples, draws(3, 200, 7))
        ratios = [compare(a, b)["speedup"] for a, b in zip([20, 100, 30], [10, 50, 15])]
        self.assertEqual(describe(ratios, samples)["ci95"], [2, 2])
        self.assertEqual(describe([1], [])["ci95"], None)
        self.assertEqual(describe([3, 5, 4], samples)["median"], 4)

    def test_precision_and_direction(self):
        self.assertEqual(comparison([100, 100], [80, 81], 2)["decision"], "confirmed")
        self.assertEqual(
            comparison([100, 100], [80, 85], 20)["decision"], "inconclusive"
        )
        self.assertEqual(comparison([100, 99], [120, 120], 3)["decision"], "rejected")
        self.assertEqual(
            comparison([100, 100], [99, 101], 1)["decision"], "inconclusive"
        )

    def test_pairs_require_each_engine_and_each_round(self):
        def row(i, a):
            return dict(
                iteration=i,
                engine=a,
                pair_id=str(i),
                status="completed",
                excluded=False,
            )

        valid = [row(i, a) for i in [1, 2] for a in ["a", "b"]]
        self.assertEqual(len(matched(valid, ["a", "b"], 2)), 2)
        for problem in (
            valid[:-1],
            valid + [valid[0]],
            valid[:3] + [dict(valid[-1], pair_id="foreign")],
        ):
            with self.assertRaises(ValueError):
                matched(problem, ["a", "b"], 2)

import unittest

from tools.matrix import INPUTS, plan, rotations, standard


class Matrix(unittest.TestCase):
    def test_cells(self):
        cases = standard()
        self.assertEqual(sum(len(x["arms"]) for x in cases), 65)
        self.assertEqual(len([c for c in cases if "sweep" in c["subsets"]]), 11)
        self.assertEqual(
            {c["input_tokens"] for c in cases if "sweep" in c["subsets"]},
            set(range(10000, 110001, 10000)),
        )
        self.assertIn(128, INPUTS)
        self.assertEqual({c["concurrency"] for c in cases}, {1, 2, 4, 8})
        self.assertEqual(
            {c["content_class"] for c in cases}, {"code", "prose", "conversation"}
        )

    def test_mirrored_rounds_and_failed_capability(self):
        self.assertEqual(
            "".join("".join(x) for x in rotations(["A", "B"], 8)), "ABBABAAB" * 2
        )
        arms = ["a", "b", "c", "d"]
        orders = rotations(arms, 8)
        self.assertEqual([x[::-1] for x in orders[:4]], orders[4:])
        m = dict(
            protocol=dict(repetitions=8, aa_blocks=1, warmups=1, default_check=None),
            cases=[dict(case_id="c", arms=arms)],
            baseline="a",
            engines={
                arm: dict(unsupported={} if arm != "d" else {"c": "unavailable"})
                for arm in arms
            },
        )
        runs = list(plan(m))
        self.assertEqual(len([r for r in runs if r["phase"] == "aa"]), 8)
        self.assertEqual(
            len([r for r in runs if r["phase"] == "measure" and r["engine"] == "a"]), 8
        )
        self.assertEqual(len([r for r in runs if r["engine"] == "d"]), 1)

    def test_history_interleaves_while_preserving_four_arm_rotations(self):
        main=["a","b","c","d"]
        rounds=rotations(main+["history"],8)
        self.assertEqual([[k for k in r if k!="history"] for r in rounds], rotations(main,8))
        self.assertEqual([r[::-1] for r in rounds[:4]],rounds[4:])
        self.assertEqual({r.index("history") for r in rounds},set(range(5)))

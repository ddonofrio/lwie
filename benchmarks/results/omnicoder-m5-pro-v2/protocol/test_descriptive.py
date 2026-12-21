"""Check sample counts, traceability and qualifications for the shorter campaign."""

import unittest
from types import SimpleNamespace

from descriptive import count_for, select, verify_cell, diagnostic_sources
from tools.matrix import standard


class Observations(unittest.TestCase):
    def test_exact_matrix_per_scope(self):
        rows = standard()
        main = [(c, arm) for c in rows for arm in c["arms"] if c["concurrency"] == 1]
        self.assertEqual(sum(count_for(c, True) == 8 for c, arm in main), 8)
        self.assertEqual(sum(count_for(c, True) == 1 for c, arm in main), 41)
        self.assertEqual(sum(count_for(c, False) == 1 for c in rows), len(rows))

    def test_unique_matched_lanes(self):
        c = dict(case_id="code-50000-1024-x2", arms=["llama", "lwie"])
        rows = [dict(phase="measure", engine=arm, visit="first", case_id=c["case_id"],
                     iteration=1, excluded=False, status="completed", pair_id="a")
                for arm in c["arms"]]
        self.assertEqual(len(select(rows, c, "first", 1)), 1)
        for bad in (rows[:1], rows + rows, [rows[0], dict(rows[1], excluded=True)],
                    [rows[0], dict(rows[1], status="mismatch")],
                    [rows[0], dict(rows[1], pair_id="b")]):
            with self.assertRaises(ValueError):
                select(bad, c, "first", 1)

    def test_dialogue_mismatch_is_a_diagnostic_for_both_engines(self):
        c = dict(content_class="conversation", input_tokens=10000, case_id="dialogue")
        sources = [dict(phase="measure", engine=k, case_id=c["case_id"], visit="first",
                        status=status, iteration=1, excluded=False, pair_id="pair",
                        trial_id="trial-" + k, run_id=k, experiment_id="short",
                        validation={"first_mismatch": {"index":770, "unit":"token", "lane":0,
                            "expected":[0]*4+[49813], "actual":[0]*4+[29262]}})
                   for k, status in (("llama-mtp", "completed"), ("lwie-mtp", "mismatch"))]
        self.assertEqual(set(diagnostic_sources(sources, c, "first")), {"llama-mtp", "lwie-mtp"})
        for rows in (sources[:1], sources * 2, [sources[0],dict(sources[1],status="failed")]):
            with self.assertRaises(ValueError):
                diagnostic_sources(rows, c, "first")

    def test_a_single_observation_has_no_confidence_interval(self):
        result = dict(runs=[dict(run="a")], controls=[dict(run="b")],
                      stats={"generation_tps":{"n":1, "ci95":None}},
                      decision="exploratory")
        verify_cell(result, 1)
        for bad in (dict(result, decision="confirmed"), dict(result, runs=[]),
                    dict(result, stats={"generation_tps":{"n":1, "ci95":[1,1]}})):
            with self.assertRaises(ValueError):
                verify_cell(bad, 1)

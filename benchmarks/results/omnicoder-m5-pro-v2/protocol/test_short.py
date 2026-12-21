"""Check scope, launch order and restart boundaries without hardware."""

import unittest
from collections import Counter
from types import SimpleNamespace

from short import active_events, child_manifest, finished_processes, rest_after
from tools.matrix import plan, standard


def scheduled(manifest):
    return SimpleNamespace(
        cases={c["case_id"]: c for c in manifest["cases"]},
        events={e["trial_id"]: e for e in plan(manifest)},
    )


class ShortCampaign(unittest.TestCase):
    def setUp(self):
        cases = standard()
        arms = {arm for case in cases for arm in case["arms"]}
        self.parent = dict(
            cases=cases,
            engines={
                arm: dict(unsupported={
                    c["case_id"]: "capacity" for c in cases
                    if c["concurrency"] > 1 and arm in c["arms"]
                }) for arm in arms
            },
            protocol=dict(aa_blocks=1, warmups=1, repetitions=8, rest_s=30,
                          default_check=None, declared_differences=[]),
            validation={},
            baseline="llama",
        )
        self.child = child_manifest(self.parent, "2026-12-21T00:00:00Z")
        self.events = active_events(scheduled(self.parent), scheduled(self.child))
        self.cases = scheduled(self.child).cases

    def test_select_round_one_and_preserve_numbering(self):
        self.assertEqual(len(self.events), 41)
        self.assertTrue(all(e["phase"] == "measure" and e["iteration"] == 1 for e in self.events))
        self.assertEqual(Counter(e["case_id"] for e in self.events), {
            **{f"code-{n}-1024-x1": 5 if n == 100_000 else 4 for n in range(30_000, 110_001, 10_000)},
            "prose-10000-1024-x1": 2,
            "conversation-10000-1024-x1": 2,
        })
        self.assertEqual(self.events[0]["trial_id"], "case2-measure-1-1")
        history = [e["engine"] for e in self.events if e["case_id"] == "code-100000-1024-x1"]
        self.assertEqual(history, ["lwie-previous", "llama", "lwie", "llama-mtp", "lwie-mtp"])
        self.assertEqual(self.parent["protocol"]["repetitions"], 8)
        self.assertEqual(sum(len(c["arms"]) for c in self.child["cases"]), 65)

    def test_restart_counts_exact_visit_pairs(self):
        visits = ["first", "reset"]
        rows = [dict(trial_id=e["trial_id"], visit=v) for e in self.events[:4] for v in visits]
        self.assertEqual(finished_processes(rows, self.events, visits), 4)
        for invalid in [rows[:-1], rows[2:]]:
            with self.assertRaisesRegex(ValueError, "active plan"):
                finished_processes(invalid, self.events, visits)

    def test_rest_at_group_boundary_and_on_resume(self):
        self.assertEqual(rest_after(self.cases, None, self.events[0], 5), (None, 5))
        self.assertEqual(rest_after(self.cases, self.events[0], self.events[1], 5), (None, 5))
        self.assertEqual(rest_after(self.cases, self.events[3], self.events[4], 5), (30_000, 25))
        self.assertEqual(rest_after(self.cases, self.events[-3], self.events[-2], 5), (None, 5))
        self.assertEqual(rest_after(self.cases, self.events[-1], None, 5), (10_000, 25))


if __name__ == "__main__":
    unittest.main()

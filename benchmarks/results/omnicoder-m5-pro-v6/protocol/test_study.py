"""Check the schedule, the offline values and the text without a device."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import publish
import results
from cases import CASES, DEFAULT, FOUND, LONG, LWIE, LWIE_MTP, ROUNDS, STOCK, STOCK_MTP, rounds, schedule
from rehearse import build
from tools.validate import read


class Names(unittest.TestCase):
    def test_each_mtp_arm_says_how_many_drafts_it_makes(self):
        single, several = (FOUND[name].single for name in ("sweep-code-10000-x1", "scale-code-10000-x1"))
        self.assertEqual([results.name_of(arm, single) for arm in (STOCK_MTP, LWIE_MTP, DEFAULT)], ["llama.cpp · MTP, 4 drafts", "LWIE · MTP, 4 drafts", "LWIE · adaptive MTP"])
        self.assertEqual([results.name_of(arm, several) for arm in (STOCK_MTP, LWIE_MTP)], ["llama.cpp · MTP, 4 drafts", "LWIE · adaptive MTP"])


class Schedule(unittest.TestCase):
    def test_every_point_has_the_rounds_of_its_engine(self):
        plan = schedule()
        self.assertEqual((len(plan), len(FOUND)), (len(set(plan)), len(CASES)))
        for case in CASES:
            for arm in case.arms:
                self.assertEqual([i for i, c, a in plan if (c, a) == (case, arm)], list(range(1, rounds(arm) + 1)))

    def test_one_request_runs_as_lwie_is_served(self):
        for case in CASES:
            self.assertEqual({DEFAULT, LWIE_MTP} & set(case.arms), {DEFAULT if case.single else LWIE_MTP})

    def test_a_second_request_runs_at_the_control_points_only(self):
        twice = {(c.name, a) for c in CASES for a in c.arms if c.visits(a) == 2}
        self.assertEqual(twice, {(f"sweep-code-{n}-x1", a) for n in (10_000, 110_000) for a in (STOCK, STOCK_MTP, LWIE)})


class Values(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.work = Path(folder.name) / "work"
        build(cls.work)
        cls.summary = results.summarize(cls.work)
        cls.index = results.Index(cls.summary)

    def test_known_speeds_are_recovered(self):
        name = "scale-code-10000-x8"
        self.assertAlmostEqual(self.index.value(name, LWIE, "prefill_tps") / 500, 1.006, delta=0.001)
        self.assertAlmostEqual(self.index.value(name, STOCK, "generation_tps") / 240, 1.008, delta=0.001)
        self.assertAlmostEqual(self.index.value(name, STOCK, "reply_peak") / 2**30, 13.9, delta=0.001)

    def test_a_refused_process_is_listed_and_its_repetition_counts(self):
        one, = self.summary["refused"]
        self.assertEqual((one["attempt"], one["reasons"]), (1, ["the GPU ran at 1500 of 1620 MHz"]))
        self.assertEqual(self.index.stat(one["case"], one["arm"], "total_ns")["n"], rounds(one["arm"]))

    def test_drafts_count_up_to_the_first_difference(self):
        row = self.index.rows["text-conversation-10000-x1", STOCK_MTP, "first"]
        self.assertEqual((row["shared_tokens"], len(row["drafts"])), (None, ROUNDS[STOCK]))
        self.assertEqual(self.index.rows["text-conversation-10000-x1", DEFAULT, "first"]["parts_at"], [[770], [770]])

    def test_every_metric_has_a_verdict(self):
        found = results.verdicts(self.summary)
        self.assertEqual({v["result"] for v in found}, {"ahead"})
        self.assertIn(("long-code-125000-x1", DEFAULT, "prompt_peak"), {(v["case"], v["arm"], v["metric"]) for v in found})

    def test_derived_prompts_have_their_length(self):
        lanes = read(self.work / "lanes.json")
        self.assertEqual(len(read(self.work / lanes[f"individual-code-{LONG}-1"][0])), LONG)
        texts = [tuple(read(self.work / lanes[f"scale-prose-10000-{n}"][0])) for n in range(1, 9)]
        self.assertEqual((len(set(texts)), {len(t) for t in texts}), (8, {10_000}))

    def test_a_reply_outside_the_rule_is_told_with_its_logits(self):
        row = dict(case="prose-prose-10000-x8", arm=LWIE_MTP, request=7, token=9, llama_cpp=3, lwie=1, difference=0.005, passes=False, order=[[1, 5.2], [2, 5.1], [3, 5.05], [4, 4.0]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "judged.json"
            path.write_text(json.dumps([row, row | dict(request=8, passes=True)]))
            text = "\n".join(publish.judged(path))
        for part in ("1 pass the rule and 1 does not", "LWIE wrote token 1, its first choice", "token 3, its third"):
            self.assertIn(part, text)

    def test_the_release_is_rebuilt_and_written_as_text(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            publish.package(self.work, root / "data")
            publish.reproduce(root / "data", root / "again")
            publish.unpack(root / "data/evidence", root / "out")
            seen = read(next((root / "out/conditions/runs").glob("*.before.json")))
            text, section = publish.report(root), publish.front(root)
            figures = {p.stem for p in (root / "data/results/figures").glob("*.png")}
        self.assertFalse(set(seen) & set(publish.PRIVATE))
        self.assertIn("No number here is a measurement", text)
        self.assertEqual({name for name in figures if f"figures/{name}.png" in text}, figures)
        for after in ("### B", "Every other speed figure"):
            around = f"a\n{publish.SECTION}\nold\n{after}\nb\n"
            self.assertEqual(publish.replace_section(around, section), f"a\n{section}\n{after}\nb\n")


if __name__ == "__main__":
    unittest.main()

"""Check the schedule, the driver of several requests and the offline values without a device."""

import contextlib
import importlib.util
import io
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

import publish
import results
from cases import CASES, DEFAULT, FOUND, LONG, LWIE, LWIE_MTP, ROUNDS, SERIES, STOCK, STOCK_MTP, schedule
from rehearse import build
from tools.validate import read

ROOT = Path(__file__).resolve().parents[4]


class Names(unittest.TestCase):
    def test_each_mtp_arm_says_how_many_drafts_it_makes(self):
        single, several = (FOUND[name].single for name in ("sweep-code-10000-x1", "scale-code-10000-x1"))
        self.assertEqual([results.name_of(arm, single) for arm in (STOCK_MTP, LWIE_MTP, DEFAULT)], ["llama.cpp · MTP, 4 drafts", "LWIE · MTP, 4 drafts", "LWIE · adaptive MTP"])
        self.assertEqual([results.name_of(arm, several) for arm in (STOCK_MTP, LWIE_MTP)], ["llama.cpp · MTP, 4 drafts", "LWIE · adaptive MTP"])


class Schedule(unittest.TestCase):
    def test_both_engines_run_at_every_point_of_both_rounds(self):
        plan = schedule()
        self.assertEqual((len(plan), len(set(plan)), len(FOUND)), (ROUNDS * 96, ROUNDS * 96, len(CASES)))
        for case in CASES:
            self.assertEqual({a.replace(STOCK, LWIE) for a in case.arms if a.startswith(STOCK)}, {a for a in case.arms if a in (LWIE, LWIE_MTP)})

    def test_the_second_round_mirrors_the_first(self):
        for case in CASES:
            one, two = ([arm for i, c, arm in schedule() if (i, c) == (n, case)] for n in (1, 2))
            self.assertEqual(one, two[::-1])

    def test_a_second_request_runs_at_the_control_points_only(self):
        twice = {(c.name, a) for c in CASES for a in c.arms if c.visits(a) == 2}
        self.assertEqual(twice, {(f"sweep-code-{n}-x1", a) for n in (10_000, 110_000) for a in (STOCK, STOCK_MTP, LWIE, LWIE_MTP)})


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
        self.assertAlmostEqual(self.index.value(name, STOCK, "generation_tps") / 240, 1.006, delta=0.001)
        self.assertAlmostEqual(self.index.value(name, STOCK, "reply_peak") / 2**30, 13.9, delta=0.001)

    def test_a_refused_process_is_listed_and_its_repetition_counts(self):
        one, = self.summary["refused"]
        self.assertEqual((one["attempt"], one["reasons"]), (1, ["the GPU ran at 1500 of 1620 MHz"]))
        self.assertEqual(self.index.stat(one["case"], one["arm"], "total_ns")["n"], ROUNDS)

    def test_drafts_count_up_to_the_first_difference(self):
        rows = [self.index.rows["text-conversation-10000-x1", arm, "first"] for arm in (STOCK_MTP, LWIE_MTP)]
        self.assertEqual({r["shared_tokens"] for r in rows}, {770})
        self.assertTrue(all(d["verifications"] < 257 for r in rows for d in r["drafts"]))
        self.assertIsNone(self.index.rows["text-prose-10000-x1", LWIE_MTP, "first"]["shared_tokens"])

    def test_every_metric_has_a_verdict(self):
        found = results.verdicts(self.summary)
        self.assertEqual({v["result"] for v in found}, {"ahead"})
        self.assertIn(("long-code-125000-x1", DEFAULT, "prompt_peak"), {(v["case"], v["arm"], v["metric"]) for v in found})

    def test_derived_prompts_have_their_length(self):
        lanes = read(self.work / "lanes.json")
        self.assertEqual(len(read(self.work / lanes[f"individual-code-{LONG}-1"][0])), LONG)
        texts = [tuple(read(self.work / lanes[f"scale-prose-10000-{n}"][0])) for n in range(1, 9)]
        self.assertEqual((len(set(texts)), {len(t) for t in texts}), (8, {10_000}))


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
        around = f"a\n{publish.SECTION[0]}\nold\n{publish.SECTION[1]}\nb\n"
        self.assertEqual(publish.replace_section(around, section), f"a\n{section}\n{publish.SECTION[1]}\nb\n")


class Driver(unittest.TestCase):
    """The installer fits the sources of the checked-out version."""

    def test_installs_into_this_version(self):
        spec = importlib.util.spec_from_file_location("current_install", SERIES / "parallel/install.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            tree = Path(tmp) / ("0" * 40)
            tree.mkdir()
            data = subprocess.check_output(["git", "-C", ROOT, "archive", "HEAD", "modules", "sdk"])
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(tree, filter="data")
            module.install(tree)
            metal = (tree / "modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs").read_text()
            driver = (tree / "modules/apple-m5-pro/qwen3.5/plugin/src/parallel.rs").read_text()
        self.assertEqual(metal.count("self.batch(input, max, emit)"), 1)
        self.assertIn("speculate_emitting(", driver)


if __name__ == "__main__":
    unittest.main()

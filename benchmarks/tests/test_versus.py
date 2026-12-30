import argparse
import contextlib
import copy
import hashlib
import io
import itertools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from tests import stub_engines
from tools import new_texts, steady, versus, versus_charts, versus_report

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/qwen4-m5-pro"
PLAN = json.loads((FOLDER / "plan.json").read_text())
BETS = json.loads((FOLDER / "bets.json").read_text())
SMALL = {
    "tokens": 16, "free_disk_gib": 0, "splash_slots": 6614, "memory_ceiling_bytes": 20_030_000_000,
    "stages": {
        "main": {"processes": ["splash", "lwie", "lwie", "splash"], "cells": ["L:code", "G:code"], "rounds": 2, "rotate": True},
        "depth": {"processes": ["splash", "lwie"], "cells": ["D:code-32k"], "rounds": 1, "rotate": False},
    },
}
PROMPTS = {"code": "a", "code-32k": "b"}


class Bed:
    """A stand-in for the testbed. The GPU is slow while the visits run whose places are in `slow`."""

    def __init__(self, slow):
        self.slow, self.visits = slow, 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def before(self, label):
        return {"label": label, "gpu_c": 60.0}

    @contextlib.contextmanager
    def during(self, _):
        self.start = steady.now()
        yield self

    @property
    def samples(self):
        """Read again after every visit, with a sample for each 1 ms up to now."""
        mhz = 1400 if self.visits in self.slow else 1620
        one = 10**6
        rows = [{"start_ns": at, "end_ns": at + one, "mhz": mhz, "busy": 100, "top_mhz": 1620.0} for at in range(self.start, steady.now(), one)]
        return rows + [{"end_ns": row["end_ns"], "gpu_c": 90, "rpm": 4900, "rpm_max": 4900, "held": True, "system_w": 70} for row in rows]


def steadily(out, plan, prompts, rates, slow=(), **environment):
    """A run with stand-ins for the engines, the testbed and the new texts."""
    bed, judge = Bed(slow), steady.judge

    def judged(*given):
        verdict = judge(*given)
        bed.visits += 1
        return verdict

    def make(path, wanted):
        path.write_text(json.dumps({name: [f"{name} {number}" for number in range(count)] for name, (_, count) in wanted.items()}))

    with mock.patch.object(steady, "Testbed", lambda _: bed), mock.patch.object(steady, "judge", judged), mock.patch.object(new_texts, "make", make):
        return stub_engines.run(out, plan, prompts, rates, **environment)


def visit(engine, process, series="L", prompt="code", rate=100.0, number=0, **own):
    """A record as the client writes it, of 1,024 tokens in 512 cycles."""
    status = lambda batches: {"status": {"scheduler": {"decode_batches": batches}} if engine == "splash" else None, "swapusage": "used = 280.00M"}  # noqa: E731
    record = {
        "engine": engine, "stage": "main", "process": process, "round": number, "series": series, "prompt": prompt, "limit": 1024, "request_body": "{}",
        "before": status(7), "after": status(519), "slow": [], "text": f"{number}", "reasoning": "x" if engine == "splash" else "", "usage": {"completion_tokens": 1024},
        "result": {"seed": number, "speculation": {"cycles": 512}, "passes": [stub_engines.PASS]} if engine == "lwie" else {}, "finish": "length", "error": None, "problems": [],
        "tok_s": rate, "ttft_s": 0.5, "request_s": 10.0, "peak_footprint_bytes": 18_000_000_000, "peak_metal_bytes": None,
    }
    return record | own


def session(rates, spread=1.0, visits=8):
    """The figures of a main stage with these rates, in eight processes of each engine."""
    random = np.random.default_rng(1)
    return [
        versus_report.facts(visit(engine, f"main-{engine}-{process}", series, prompt, rate + random.normal(0, spread), number))
        for engine, rate in rates.items() for process in range(8) for series in "LG" for prompt in versus_report.SHORT for number in range(visits)
    ]


def deep(rates):
    return [
        versus_report.facts(visit(engine, f"depth-{engine}-{process}", "D", prompt, rate + process * (1 if engine == "splash" else -1), stage="depth"))
        for engine, rate in rates.items() for process in range(3) for prompt in versus_report.LONG.values()
    ]


def processes(rows, growth=0):
    names = dict.fromkeys((row["process"], row["engine"], row["stage"]) for row in rows)
    return [{"process": name, "engine": engine, "stage": stage, "finished": True, "failure": None, "checked": [], "free_disk_bytes": 20 << 30, "load_s": 5.0, "slots": 1, "swap_growth_bytes": growth} for name, engine, stage in names]


def fidelity(mix=True, prompt=True):
    count = {"same_top": 0.95, "overlap": 0.96, "positions": 4096}
    report = lambda passes: {"overall": count, "kinds": {"code": count, "prose": count}, "passes": passes}  # noqa: E731
    itself = {"code": {"same_top": 0.9829, "overlap": 0.9858}, "prose": {"same_top": 0.9458, "overlap": 0.9544}}
    return {"own": {"same_top": 0.9644, "overlap": 0.9701}, "own_kinds": itself, "routes": [
        {"kind": "mix", "name": "replay 1", "sizes": {"1": 10, "2": 20, "16": 70}, "report": report(mix)},
        {"kind": "plain", "name": "plain steps", "sizes": {}, "report": report(False)},
        {"kind": "prompt", "name": "prompt pass", "sizes": {}, "report": report(prompt)},
    ]}


def limits(width):
    return {name: dict.fromkeys(versus_report.SHORT, value) for name, value in (("half_width_tok_s", width), ("smallest_lead_tok_s", 4))}


def decision(block, wide=(), width=2.0):
    return {"block": block, "half_widths_tok_s": dict.fromkeys(versus_report.SHORT, width), "wide": list(wide)}


def judge(rows, own=None, growth=0, record=None, extended=(decision(1),)):
    return versus_report.reduce(rows, own or processes(rows, growth), PLAN, record, BETS, extended)


class Statistics(unittest.TestCase):
    def test_the_interval_is_that_of_the_baseline(self):
        # L code of issue #42: medians 111.5, 112.8, 110.5 and 112.2 give 110.2 to 113.3.
        low, high = versus_report.interval([[111.5], [112.8], [110.5], [112.2]])
        self.assertAlmostEqual(low, 110.2, delta=0.05)
        self.assertAlmostEqual(high, 113.3, delta=0.05)

    def test_equal_engines_show_no_difference(self):
        """Two engines with the same rates and drifting processes are told apart in few sessions."""
        random, called = np.random.default_rng(3), 0
        with mock.patch.object(versus_report, "DRAWS", 1000):
            for _ in range(100):
                groups = [[list(100 + random.normal(0, 1) + random.normal(0, 3, 16)) for _ in range(4)] for _ in range(2)]
                called += versus_report.verdict(versus_report.difference(*groups), 1) != "no difference shown"
        self.assertLessEqual(called, 5)

    def test_equal_neighbors_show_no_difference(self):
        """The same with a trend and a drift from pair to pair, and the interval of the pairs."""
        random, called = np.random.default_rng(4), 0
        with mock.patch.object(versus_report, "DRAWS", 1000):
            for _ in range(100):
                drift = random.normal(0, 3, 8) - np.arange(8)
                groups = [[list(100 + shift + random.normal(0, 1) + random.normal(0, 3, 8)) for shift in drift] for _ in range(2)]
                called += versus_report.verdict(versus_report.difference(*groups, paired=True), 1) != "no difference shown"
        self.assertLessEqual(called, 5)

    def test_a_clear_difference_is_named_for_the_right_engine(self):
        fast, slow = ([[rate + process + shift for shift in range(5)] for process in range(4)] for rate in (120, 100))
        self.assertEqual(versus_report.verdict(versus_report.difference(fast, slow), 1), "LWIE higher")
        self.assertEqual(versus_report.verdict(versus_report.difference(slow, fast), 1), "LWIE lower")
        self.assertEqual(versus_report.verdict(versus_report.difference(slow, fast), -1), "LWIE faster")

    def test_neighbors_are_paired_and_other_sessions_are_not(self):
        """A drift that moves both processes of a pair leaves the interval of the pairs narrow."""
        rows = {engine: {f"main-{engine}-{number}{'~2' if number == 3 else ''}": [100 + lead - 5 * number + shift for shift in range(-2, 3)] for number in range(1, 5)} for engine, lead in (("lwie", 3), ("splash", 0))}
        change = versus_report.contrast(rows["lwie"], rows["splash"])
        self.assertTrue(change["paired"])
        self.assertEqual(versus_report.verdict(change, 1), "LWIE higher")
        other = {f"main-{number}": group for number, group in enumerate(rows["splash"].values())}
        change = versus_report.contrast(rows["lwie"], other)
        self.assertFalse(change["paired"])
        self.assertEqual(versus_report.verdict(change, 1), "no difference shown")

    def test_one_process_decides_nothing(self):
        self.assertIsNone(versus_report.difference([[1.0, 2.0]], [[3.0], [4.0]]))
        self.assertIsNone(versus_report.interval([[1.0, 2.0]]))


class Records(unittest.TestCase):
    def test_all_cycles_count_in_both_engines(self):
        for engine in ("splash", "lwie"):
            row = versus_report.facts(visit(engine, "p"))
            self.assertEqual(row["cycles"], 512)
            self.assertAlmostEqual(row["tokens_per_cycle"], 1023 / 512)
            self.assertAlmostEqual(row["ms_per_cycle"], 1023 / 512 / 100 * 1e3)

    def test_the_start_of_a_reply_has_figures_of_its_own(self):
        pieces = [[10**9 * (2 + place), 1] for place in range(16)]
        row = versus_report.facts(visit("lwie", "p", start_ns=10**9, emissions=pieces, result={"passes": [stub_engines.PASS] * 100}))
        self.assertEqual(row["eighth_s"], 2.0)  # The second of sixteen pieces
        self.assertEqual(row["early_misses"], 64)  # Two tokens and one missing expert a pass
        self.assertIsNone(versus_report.facts(visit("splash", "p"))["early_misses"])

    def test_swap_is_read_in_bytes(self):
        self.assertEqual(versus_report.swap_bytes("total = 2048.00M  used = 1.50M  free = 1.00M"), 3 << 19)
        self.assertEqual(versus_report.swap_bytes("used = 2.00G"), 2 << 30)
        self.assertIsNone(versus_report.swap_bytes(""))

    def test_a_short_reply_counts_and_a_cached_one_does_not(self):
        short = versus_report.facts(visit("lwie", "p", usage={"completion_tokens": 900}, problems=["900 output tokens"]))
        self.assertEqual((short["short"], short["left_out"]), (True, ""))
        self.assertEqual(versus_report.facts(visit("lwie", "p", problems=["cached prompt tokens"]))["left_out"], "cached prompt tokens")

    def test_a_text_that_came_before_is_told_from_a_new_one(self):
        words = [f"w{number}" for number in range(24)]
        asked = json.dumps({"messages": [{"role": "user", "content": " ".join(words)}]})
        share = lambda text: versus_report.repeated(visit("lwie", "p", request_body=asked, text=text))  # noqa: E731
        self.assertEqual(share(" ".join(words)), 1)  # From the request
        self.assertEqual(share(" ".join(words[::-1])), 0)
        self.assertEqual(share(" ".join(words[::-1] * 2)), 13 / 37)  # From the reply itself
        self.assertIsNone(share("a word"))

    def test_reasoning_is_found_where_each_engine_puts_it(self):
        self.assertFalse(versus_report.facts(visit("splash", "p", reasoning=""))["reasoning"])
        self.assertFalse(versus_report.facts(visit("lwie", "p", text="</think>\n\nHi"))["reasoning"])
        self.assertTrue(versus_report.facts(visit("lwie", "p", text="Cut before its end"))["reasoning"])


@mock.patch.object(versus_report, "DRAWS", 1000)
class Edits(unittest.TestCase):
    def test_a_reply_without_reasoning_has_none(self):
        """lwied sends no </think> then, and its whole text is the reply."""
        self.assertFalse(versus_report.reasons(visit("lwie", "p", "E", text="def f(): pass")))
        self.assertTrue(versus_report.reasons(visit("lwie", "p", "E", text="Let me think</think>def f(): pass")))
        self.assertTrue(versus_report.reasons(visit("splash", "p", "EG")))


class Acceptance(unittest.TestCase):
    def test_a_faster_engine_passes(self):
        found = judge(session({"splash": 100, "lwie": 110}) + deep({"splash": 100, "lwie": 90}), record=fidelity())
        self.assertEqual([mark for mark, _ in found["goals"].values()], [True, True, True])
        self.assertTrue(found["result"])
        text = versus_report.write(found, "T")
        self.assertIn("passes the acceptance", text)
        self.assertIn("`code-32k`, generation rate: **LWIE is slower**", text)
        close = judge(session({"splash": 100, "lwie": 110}) + deep({"splash": 100, "lwie": 99.9}))
        self.assertIn("generation rate: LWIE's median is worse, and the visits show no difference", versus_report.write(close, "T"))

    def test_a_slower_engine_fails(self):
        found = judge(session({"splash": 110, "lwie": 100}))
        self.assertIs(found["goals"]["Speed"][0], False)
        self.assertIn("The version fails", versus_report.write(found, "T"))

    def test_a_gain_inside_the_noise_fails(self):
        found = judge(session({"splash": 100.0, "lwie": 100.3}, spread=6))
        self.assertIs(found["goals"]["Speed"][0], False)
        text = versus_report.write(found, "T")
        self.assertIn("no difference shown", text)
        self.assertIn("6 on `code-new`", text.partition("## ")[0])

    def test_too_few_visits_decide_nothing(self):
        self.assertIsNone(judge(session({"splash": 100, "lwie": 120}, visits=4))["goals"]["Speed"][0])
        self.assertIsNone(judge([])["result"])
        self.assertIn("Not measured.", versus_report.write(judge([]), "T"))

    def test_an_added_block_that_is_missing_leaves_the_speed_open(self):
        rows = session({"splash": 100, "lwie": 120})
        self.assertTrue(judge(rows)["goals"]["Speed"][0])
        self.assertIsNone(judge(rows, extended=())["goals"]["Speed"][0])
        found = judge(rows, extended=[decision(1, ["code-new"], 5.0)])
        self.assertIsNone(found["goals"]["Speed"][0])
        self.assertIn("`code-new`: 64 of 96 visits in one engine", found["goals"]["Speed"][1])

    def test_the_width_says_nothing_about_who_is_ahead(self):
        rows = session({"splash": 100, "lwie": 110}, spread=3)
        moved = [row | {"tok_s": row["tok_s"] - 40} if row["engine"] == "lwie" else row for row in rows]
        for prompt, width in versus_report.half_widths(rows).items():
            self.assertAlmostEqual(width, versus_report.half_widths(moved)[prompt])
        self.assertEqual(versus.wide({"code": 4.0, "code-new": 4.1, "prose": None}, dict.fromkeys(versus_report.SHORT, 4.0)), ["code-new"])

    def test_the_default_load_is_compared_with_its_neighbor(self):
        rows = [
            versus_report.facts(visit("lwie", f"shipped-{arm}-{number}", "S", prompt, rate + number, stage="shipped", text="same", peak_footprint_bytes=peak))
            for arm, slow, peak in (("lwie", 0, 1), ("lwie-default", 3, PLAN["memory_ceiling_bytes"])) for number in range(1, 7)
            for prompt, rate in (("code", 100), ("code-4k", 100 - slow - number % 2))
        ]
        found = judge(rows)
        self.assertEqual((found["main"], found["depth"]), ({}, {}))
        text = versus_report.write(found, "T")
        self.assertIn("| `code` | Tokens/s | 103.5 | 103.5 | +0.0 (+0.0 to +0.0), +0.0% | no difference shown |", text)
        self.assertIn("| `code-4k` | Tokens/s | 100.0 | 103.0 | -3.0 (-3.0 to -3.0), -2.9% | **the default is worse** |", text)
        self.assertIn("`code-4k` 6 of 6", text)
        self.assertNotIn("the sizes of the passes say", text)
        rows[-1] |= {"reply_sha256": "other", "pass_rows": [3, 2]}
        rows[0] |= {"left_out": "cached prompt tokens"}
        rows[11] |= {"pass_rows": [3, 4]}
        text = versus_report.write(judge(rows), "T")
        self.assertIn("- `code-4k`, shipped-6: pass 2 is the first of another size, 2 rows by default and 4 as compared.", text)
        self.assertIn("1 of 24 visits found cached prompt tokens. **None should, and they are left out.**", text)
        self.assertIs(found["goals"]["Memory"][0], False)  # What ships has to stay under the ceiling too

    def test_memory_needs_every_length_and_level_swap(self):
        rows = session({"splash": 100, "lwie": 110})
        self.assertIsNone(judge(rows)["goals"]["Memory"][0])
        rows += deep({"splash": 100, "lwie": 100})
        self.assertTrue(judge(rows)["goals"]["Memory"][0])
        passes, notes = judge(rows, growth=1 << 20)["goals"]["Memory"]
        self.assertIs(passes, False)
        for name in ("LWIE", "Splash"):  # The growth of both is shown, and LWIE's decides
            self.assertRegex("\n".join(notes), rf"swap, {name}: grew in (\d+) of \1 processes, at most \+1\.0 MiB")
        high = copy.deepcopy(rows)
        high[-1]["peak_footprint_bytes"] = PLAN["memory_ceiling_bytes"]
        self.assertIs(judge(high)["goals"]["Memory"][0], False)
        high = [row | {"peak_footprint_bytes": 19_200_000_000} if row["engine"] == "lwie" else row for row in rows]
        line = versus_report.memory_table({"plan": PLAN, "counted": high})[2]
        self.assertTrue(line.startswith("| Short | 19.20 (19.20–19.20)"), line)
        self.assertTrue(line.endswith("| -0.83 | +1.20 |"), line)  # Under the ceiling, and above Splash

    def test_fidelity_needs_both_routes(self):
        self.assertTrue(versus_report.faithful(fidelity())[0])
        self.assertIs(versus_report.faithful(fidelity(prompt=False))[0], False)
        self.assertIsNone(versus_report.faithful(None)[0])
        text = versus_report.fidelity_part(fidelity())
        self.assertIn("| Splash with itself | 98.29% | 98.58% | 94.58% | 95.44% |", text)
        self.assertIn("| replay 1 | 95.00% | 96.00% | 95.00% | 96.00% |", text)
        self.assertIsNone(versus_report.faithful({"routes": fidelity()["routes"][:2]})[0])

    def test_every_bet_has_a_row_and_no_estimate_becomes_a_result(self):
        text = versus_report.bets_table(BETS)
        self.assertEqual(len(text), len(BETS) + 2)
        for bet, line in zip(BETS, text[2:]):
            self.assertEqual("not measured" in line, bet["measured"] is None)
            if bet["measured"]:
                self.assertLessEqual({"result", "runs", "spread", "evidence"}, set(bet["measured"]))


class Charts(unittest.TestCase):
    def test_a_point_needs_the_same_visits_in_both_engines_and_two_rounds(self):
        rows = session({"splash": 100.0, "lwie": 120.0}, visits=2)
        chart, gaps = versus_charts.points(rows, "generation", "short-sampled")
        self.assertEqual((gaps, {versus_charts.standing(sides, "splash", "generation") for sides in chart.values()}), ([], {"LWIE ahead"}))
        self.assertEqual((chart["code"]["lwie"]["processes"], chart["code"]["lwie"]["visits"]), (8, 16))
        self.assertEqual(versus_charts.points(rows[1:], "generation", "short-sampled")[1], ["code: Splash 1.9.1 has 15 visits in 8 processes, LWIE has 16 visits in 8 processes"])
        once = [row for row in rows if row["process"].endswith("-1")]
        self.assertIn("code: 1 rounds of LWIE", versus_charts.points(once, "generation", "short-sampled")[1])
        self.assertIn("code: 0 rounds of LWIE", versus_charts.points(rows, "wired", "short-sampled")[1])

    def test_a_point_behind_splash_is_in_the_report_and_a_level_one_is_not(self):
        rows = session({"splash": 100.0, "lwie": 90.0}, visits=2)
        for row in rows:  # The first token of one prompt differs by less than its processes do
            row["ttft_s"] = 0.5 + int(row["process"][-1]) / 100 + (0.001 if row["engine"] == "lwie" and row["prompt"] == "code" else 0)
        with tempfile.TemporaryDirectory() as folder:
            _, lost = versus_charts.make(judge(rows), "T", Path(folder))
            text = (Path(folder) / "report.md").read_text()
        part = text.partition("## Where Splash is ahead")[2].partition("## Side by side")[0]
        self.assertEqual((part.count("| Generation, tokens/s |"), part.count("First token")), (8, 0))
        self.assertEqual(sum("first-token" in one and one.endswith("level") for one in lost), 2)

    def test_only_whole_charts_are_drawn(self):
        rows = session({"splash": 100.0, "lwie": 120.0}, visits=2)
        with tempfile.TemporaryDirectory() as folder:
            gaps, lost = versus_charts.make(judge(rows), "T", Path(folder))
            text = (Path(folder) / "report.md").read_text()
            drawn = {file.stem for file in (Path(folder) / "charts").iterdir()}
        self.assertEqual(lost, [])
        self.assertIn("- generation-length-long: code-4k: 0 rounds of LWIE.", text)
        self.assertNotIn("Where Splash is ahead", text)
        self.assertEqual(drawn, {f"{measure}-{group}" for measure in ("generation", "first-token", "request") for group in ("short-sampled", "short-greedy")} | {"memory-short-sampled"})
        self.assertTrue(all(f"charts/{name}.png" in text for name in drawn))
        self.assertIn("generation-length-long: code-4k: 0 rounds of LWIE", gaps)


class Fidelity(unittest.TestCase):
    TEXTS = [{"name": "g-code", "kind": "code", "prompt": 2, "reply": 4}, {"name": "g-prose", "kind": "prose", "prompt": 2, "reply": 4}]

    def test_replays_take_each_process_in_turn(self):
        visits = [visit("lwie", process, "L", prompt, number=number) for process in ("a", "b") for number in range(2) for prompt in ("code", "prose")]
        taken = [[(index, own["process"], own["round"]) for index, own in chosen] for chosen in versus.replays(visits, self.TEXTS, 3)]
        self.assertEqual(taken, [[(0, "a", 0), (1, "a", 0)], [(0, "b", 0), (1, "b", 0)], [(0, "a", 1), (1, "a", 1)]])
        with self.assertRaises(versus.Refused):
            versus.replays(visits, self.TEXTS, 5)

    def test_replays_can_come_from_the_loop_s_own_program(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replies.jsonl"
            path.write_text("".join(json.dumps({"prompt": prompt, "visit": number, "seed": number, "passes": [stub_engines.PASS]}) + "\n" for prompt in range(2) for number in range(2)))
            taken = [[(index, reply["seed"]) for index, reply in chosen] for chosen in versus.replies(path, self.TEXTS, 2)]
            self.assertEqual(taken, [[(0, 0), (1, 0)], [(0, 1), (1, 1)]])
            with self.assertRaises(versus.Refused):
                versus.replies(path, self.TEXTS, 3)

    def test_the_command_goes_from_visits_to_the_comparison(self):
        """A program that copies the reference agrees with it, and one that changes a row is seen."""
        with tempfile.TemporaryDirectory() as folder:
            out, reference = Path(folder) / "out", Path(folder) / "reference"
            out.mkdir()
            rows = np.random.default_rng(0).normal(size=(4, 32)).astype("<f4")
            for text in self.TEXTS:
                own = reference / text["name"]
                own.mkdir(parents=True)
                (own / "sequences.txt").write_text(f"{len(text['name'])} 2 3 4 5 6\n")
                (own / "records.txt").write_text("".join(f"0 {prefix}\n" for prefix in range(2, 6)))
                rows.tofile(own / "logits.f32")
            (reference / "texts.json").write_text(json.dumps(self.TEXTS))
            (out / "processes.jsonl").write_text("".join(json.dumps({"process": "a", "event": event}) + "\n" for event in ("start", "end")))
            (out / "visits.jsonl").write_text("".join(json.dumps(visit("lwie", process, "L", prompt)) + "\n" for process in ("unfinished", "a") for prompt in ("code", "prose")))
            program = stub_engines.script(Path(folder) / "plain_step", f"""#!/usr/bin/env python3
import json, pathlib, shutil, sys
model, mode, sequences, dump = sys.argv[1:5]
dump = pathlib.Path(dump)
dump.mkdir()
rows = pathlib.Path({str(reference)!r}, "g-code", "logits.f32").read_bytes()
shutil.copy(sequences, dump / "sequences.txt")
(dump / "records.txt").write_text("".join(f"{{text}} {{prefix}}\\n" for text in range(2) for prefix in range(2, 6)))
(dump / "logits.f32").write_bytes(2 * (rows[::-1] if "--chunks" in sys.argv else rows))
if "--passes" in sys.argv:
    replies = [json.loads(line) for line in open(sys.argv[sys.argv.index("--passes") + 1])]
    assert [reply["prompt"] for reply in replies] == [0, 1] and replies[0]["passes"][0]["parents"] == [-1, 0, 0]
    assert len(open(sys.argv[sys.argv.index("--choices") + 1]).readlines()) == 8
assert sys.argv[sys.argv.index("--prompts") + 1] == "2,2"
print("0 passes ran twice\\nrows of the pass\\tscored positions\\n1\\t3\\n4\\t5\\nrows\\ttext")
""")
            own = ROOT / "results/qwen4-splash-baseline/reference/own.json"
            compare = versus.protocol.compare
            with mock.patch.object(versus.protocol, "compare", side_effect=lambda *given, **more: compare(*given, positions=8, **more)):
                code = versus.main(["fidelity", str(out), "--reference", str(reference), "--own", str(own), "--program", str(program), "--model", "m", "--replays", "1", "--reserve", "0"])
            self.assertEqual(code, 1)
            record = json.loads((out / "fidelity.json").read_text())
            self.assertEqual([(route["kind"], route["report"]["passes"]) for route in record["routes"]], [("mix", True), ("plain", True), ("prompt", False)])
            self.assertEqual(record["routes"][0]["sizes"], {"1": 3, "4": 5})
            self.assertEqual({source["process"] for source in record["routes"][0]["visits"]}, {"a"})
            self.assertFalse((out / "fidelity/dump").exists())
            self.assertIs(versus_report.faithful(record)[0], False)


class Checks(unittest.TestCase):
    def pair(self, **other):
        return [visit("lwie", "p", number=1), visit("lwie", "p", number=2, **other)]

    def test_two_replies_of_one_prompt_are_independent(self):
        self.assertEqual(versus.independent("lwie", self.pair()), [])

    def test_what_makes_them_dependent_is_named(self):
        cases = [
            ({"text": "1"}, "same text"), ({"result": {"seed": 1, "passes": [1]}}, "the seed 1"), ({"result": {"passes": [1]}}, "no seed"),
            ({"result": {"seed": 9}}, "passes"), ({"problems": ["cached prompt tokens"]}, "cached"), ({"request_body": '{"seed": 1}'}, "carries a seed"),
        ]
        for change, words in cases:
            self.assertIn(words, "; ".join(versus.independent("lwie", self.pair(**change))))

    def test_little_disk_refuses(self):
        with mock.patch.object(versus.shutil, "disk_usage", return_value=mock.Mock(free=15 << 30)), self.assertRaises(versus.Refused):
            versus.clear(PLAN, Path("."), [])

    def test_the_log_names_the_slots(self):
        self.assertEqual(versus.slots_in("1 of 2 chunks hold 6,614 slots.\nresident 5637 slots"), {6614, 5637})

    def test_the_plan_alternates_and_has_the_visits_of_the_ticket(self):
        for stage, wanted in (("main", 64), ("depth", 8)):
            own = PLAN["stages"][stage]
            for engine in ("splash", "lwie"):
                self.assertEqual(own["processes"].count(engine) * own["rounds"], wanted)
        self.assertEqual(set(PLAN["stages"]["depth"]["cells"]), {"G:code", *(f"D:{prompt}" for prompt in versus_report.DEPTH)})
        self.assertEqual(tuple(PLAN["new_texts"]), versus_report.DEPTH)
        self.assertEqual(PLAN["stages"]["depth"]["warm_up"], "D:code-32k")
        start = PLAN["stages"]["start"]["processes"]
        trios = [start[place:place + 3] for place in range(0, len(start), 3)]
        self.assertTrue(all(len(set(trio)) == 3 for trio in trios))
        for place in range(3):  # Each arm comes first, second and third as often
            self.assertEqual([sum(trio[place] == arm for trio in trios) for arm in versus_report.ARMS], [4, 4, 4])
        for stage in (PLAN["stages"][name] for name in ("main", "depth")):  # Processes with one number are neighbors
            order = stage["processes"]
            self.assertTrue(all(len(set(order[place:place + 2])) == 2 for place in range(0, len(order), 2)))
        edits = json.loads((FOLDER / "edits.json").read_text())
        repeat = PLAN["stages"]["repeat"]
        trios = [repeat["processes"][place:place + 3] for place in range(0, 24, 3)]
        self.assertTrue(all(set(trio) == {"splash", "splash-all", "lwie"} for trio in trios))
        self.assertEqual({cell.split(":")[1] for cell in repeat["cells"]}, set(edits))
        self.assertEqual(set(edits), set(versus_report.EDITS))
        shipped = PLAN["stages"]["shipped"]
        self.assertTrue(all(set(shipped["processes"][place:place + 2]) == {"lwie", "lwie-default"} for place in range(0, 12, 2)))
        # The long prompts begin alike. A short one between them keeps the default from reusing one for the next.
        self.assertEqual(shipped["cells"], [cell for prompt in versus_report.LONG.values() for cell in ("S:code", f"S:{prompt}")])
        for block in PLAN["extension"]["blocks"]:
            self.assertTrue(all(len(set(block[place:place + 2])) == 2 for place in range(0, len(block), 2)))
        for name, stage in PLAN["stages"].items():  # A start after another engine is slower, so each arm starts after each other one as often
            order = [stage["behind"], *stage["processes"]]
            behind = Counter(itertools.pairwise(order))
            arms = set(order)
            self.assertLessEqual(max(behind[pair] for pair in itertools.product(arms, repeat=2)) - min(behind[pair] for pair in itertools.product(arms, repeat=2)), 1, name)
            if len(arms) == 2:  # Both processes of a pair start after the same arm
                self.assertTrue(all(order[place] == order[place + 1] for place in range(0, len(order) - 1, 2)), name)
        self.assertEqual({(block[0], block[-1]) for block in PLAN["extension"]["blocks"]}, {("splash", "splash")})
        self.assertTrue(PLAN["testbed"])
        places = [sum(place for place, engine in enumerate(PLAN["stages"]["main"]["processes"]) if engine == own) for own in ("splash", "lwie")]
        self.assertEqual(*places)


class Trial(unittest.TestCase):
    def test_the_trial_tries_every_stage_and_load_of_the_plan(self):
        trial = json.loads((FOLDER / "trial.json").read_text())
        self.assertEqual(set(trial["stages"]), set(PLAN["stages"]))
        arms = lambda plan: {arm for stage in plan["stages"].values() for arm in stage["processes"]}  # noqa: E731
        self.assertEqual(arms(trial), arms(PLAN))
        self.assertEqual({key: trial[key] for key in trial if key != "stages"}, {key: PLAN[key] for key in trial if key != "stages"})
        with tempfile.TemporaryDirectory() as name:
            prompts = {cell.split(":")[1]: "x" for stage in trial["stages"].values() for cell in stage["cells"]}
            out = Path(name) / "run"
            self.assertEqual(steadily(out, trial | {"tokens": 16, "free_disk_gib": 0}, prompts, {"splash": 4000, "lwie": 1000}), 0)
            rows, own = versus_report.read(out)
            text = versus_report.write(versus_report.reduce(rows, own, trial, None, BETS), "T")  # One process of an arm decides nothing, and stops no table
            self.assertIn("**The acceptance is not decided.**", text)

    def test_the_prompts_by_length_run_alone_and_each_visit_gets_a_new_text(self):
        cells = ["G:code", "D:code-64", "D:code-4k", "D:code-64"]
        plan = SMALL | {"testbed": True, "new_texts": {"code-64": 64, "code-4k": 4000, "code-32k": 32000}, "stages": {"depth": {"behind": "splash", "warm_up": "D:code-32k", "processes": ["splash", "lwie", "lwie", "splash"], "cells": cells, "rounds": 1, "rotate": False, "new_texts": True}}}
        self.assertEqual(versus.wanted(plan), {"code-64": (64, 8 + versus.SPARES), "code-4k": (4000, 4 + versus.SPARES), "code-32k": (32000, 4 + versus.SPARES)})
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            self.assertEqual(steadily(out, plan, {"code": "x"}, {"splash": 4000, "lwie": 1000}), 0)
            visits = versus.lines(out / "visits.jsonl")
            asked = [json.loads(row["request_body"])["messages"][0]["content"] for row in visits if row["prompt"] != "code"]
            self.assertEqual((len(asked), len(set(asked))), (16, 16))
            first = {row["process"]: (row["round"], row["prompt"]) for row in reversed(visits) if row["round"] not in ("check", "discarded")}
            self.assertEqual(set(first.values()), {("warm-up", "code-32k")})
            found = versus_report.reduce(*versus_report.read(out), plan, None, BETS)
            cell = found["depth"]["D", "code-64"]["ttft_s"]
            self.assertEqual([cell[engine]["visits"] for engine in versus_report.NAMES], [4, 4])
            self.assertTrue(cell["difference"]["paired"])
            self.assertIsNone(found["result"])
            text = versus_report.write(found, "T")
            self.assertIn("## Prompts by length", text)
            self.assertIn("The clock was read during", text)
            (key, one), = found["first_long"]
            self.assertEqual((key, one["ttft_s"]["lwie"]["visits"], one["ttft_s"]["splash"]["visits"]), (("D", "code-32k"), 2, 2))
            self.assertIn("**First token of the first long prompt after a load, s**", text)
            self.assertNotIn(("D", "code-32k"), found["depth"])
            noted = [(row["process"], row["start_ns"]) for row in versus.lines(out / "verdicts.jsonl")]
            self.assertTrue(all((row["process"], row["start_ns"]) in noted for row in visits if row["round"] == "warm-up"))
            self.assertEqual(text.count("Visits without a steady Mac"), 1)
            self.assertIn("one engine. It left out none in `main` and `depth`.", text)
            self.assertIn("| 60 | 1620 (1620) of 1620 | 0 |", text)


class Defaults(unittest.TestCase):
    """The series of LWIE with its default settings, whole, with stand-ins."""

    PLAN = json.loads((ROOT / "results/qwen4-beside-splash-v2/plan.json").read_text()) | {"tokens": 16, "turn_tokens": 4, "free_disk_gib": 0}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "run"
        self.prompts = {name: name for name in (*versus_report.SHORT, *versus_report.EDITS)}

    def run_it(self, plan, **more):
        return steadily(self.out, plan, self.prompts, {"splash": 4000, "lwie": 8000}, **more)

    def test_the_whole_series_gives_every_chart(self):
        self.assertEqual(self.run_it(self.PLAN, chosen=("draft=x",)), 0)
        visits = versus.lines(self.out / "visits.jsonl")
        self.assertFalse(any("lwie_details" in row["request_body"] for row in visits))
        ours = [row for row in versus.lines(self.out / "processes.jsonl") if row["event"] == "end" and row["engine"] == "lwie"]
        self.assertTrue(all(row["started"]["status"]["model"]["device"]["settings"] == {"draft": "x"} for row in ours))
        self.assertEqual({row["round"] for row in visits if row["process"].startswith("depth-discarded")}, {"check", "discarded"})
        discarded = {row["process"] for row in visits if "discarded" in row["process"]}
        self.assertEqual(len(discarded), 1)  # Each stage ends with the engine that the next one starts behind
        for first, second in itertools.pairwise(visits):
            if second["series"] == "T":
                one, other = (json.loads(row["request_body"]) for row in (first, second))
                self.assertEqual((first["series"], first["prompt"], other["max_tokens"]), ("D", second["prompt"], 4))
                self.assertEqual((other["messages"][0], other["cache_salt"]), (one["messages"][0], one["cache_salt"]))
                self.assertEqual([row["role"] for row in other["messages"]], ["user", "assistant", "user"])
                self.assertEqual(other["messages"][1]["reasoning_content"] + other["messages"][1]["content"], first["reasoning"] + first["text"])
            elif first["process"] == second["process"] and second["round"] != "check" and first["round"] != "check":
                if second["stage"] != "depth":  # There every text is new
                    self.assertNotEqual(first["prompt"], second["prompt"])  # Or LWIE could start from what it kept
        self.assertEqual(stub_engines.cycles(self.out, STUB_CACHED="9"), 2)
        self.assertEqual(stub_engines.cycles(self.out), 0)
        self.assertEqual(stub_engines.cycles(self.out), 2)  # It is made once
        work = versus.lines(self.out / "cycles.jsonl")
        self.assertEqual(Counter(row["stage"] for row in work), {"depth": 15, "main": 17, "repeat": 13})  # With the warm-ups, and the two longest prompts once
        timed = [(row["round"], row["series"], row["prompt"]) for row in visits if row["process"] == "main-lwie-2"]
        self.assertEqual([(row["round"], row["series"], row["prompt"]) for row in work if row["stage"] == "main"], timed)
        rows, own = versus_report.read(self.out)
        found = versus_report.reduce(rows, own, self.PLAN, fidelity() | {"routes": [route | {"visits": [{"rows_a_pass": 2.5}]} for route in fidelity()["routes"]]}, BETS, work=work)
        self.assertEqual({mark for goal, (mark, _) in found["goals"].items() if goal != "Fidelity"}, {None})
        self.assertIs(found["goals"]["Fidelity"][0], True)
        with tempfile.TemporaryDirectory() as folder:
            gaps, _ = versus_charts.make(found, "T", Path(folder))
            self.assertEqual(gaps, [])
            self.assertEqual(len(list(Path(folder).glob("charts/*.png"))), 3 * 6 + 2 * 2 + 1)
            lines = (Path(folder) / "charts/first-token-second-turn.csv").read_text().splitlines()
            self.assertEqual([line.split(",")[-2] for line in lines[1:]], ["8", "8", "8", "8"])
            self.assertIn("| `code-4k`, second turn, temperature 0 |", (Path(folder) / "report.md").read_text())
            report = (Path(folder) / "report.md").read_text()
            for present in ("| 129,000 | every reply |", "| 129,000 | new text |", "## Cycles, experts and slots", "| D `code-129k` | 1.88 | 1.88 |", "## Fidelity", "2.50 rows in the mean, and the service's 2.00 on"):
                self.assertIn(present, report)
        text = versus_report.write(found, "T")
        self.assertIn("**The second turn (T)**", text)
        self.assertIn("**This short series decides no acceptance.** It has 8 replies for each point.", text)
        self.assertNotIn("the acceptance.**\n", text.replace("decides no acceptance.**", ""))
        load = {"engine": "lwie", "finished": True, "copies": 1}
        self.assertIn("LWIE ran with `prefix_snapshots` 1,", versus_report.short_series([load]))
        for absent in ("## The bets", "copied tokens in the median", "without prefix reuse", "--verify-rows"):
            self.assertNotIn(absent, text)

    def test_a_second_turn_is_made_again_after_a_new_first_one(self):
        cells = {"cells": ["G:code", "D:code-4k", "T:code-4k"], "processes": ["splash", "lwie"]}
        plan = self.PLAN | {"stages": {"depth": self.PLAN["stages"]["depth"] | cells}}
        self.assertEqual(self.run_it(plan, chosen=("draft=x",), slow={3}), 0)  # After the warm-up, the short prompt and the first turn
        rows = [row for row in versus.lines(self.out / "visits.jsonl") if row["process"] == "depth-splash-1" and row["round"] not in ("check", "warm-up") and row["series"] != "G"]
        self.assertEqual([(row["series"], row["round"]) for row in rows], [("D", 0), ("T", 0), ("D", "again"), ("T", 0)])
        texts = [json.loads(row["request_body"])["messages"][0]["content"] for row in rows]
        self.assertEqual((texts[0], texts[2]), (texts[1], texts[3]))
        self.assertNotEqual(texts[0], texts[2])
        counted = [row for row in versus_report.read(self.out)[0] if versus_report.counts(row) and row["process"] == "depth-splash-1"]
        self.assertEqual([row["series"] for row in counted], ["G", "D", "T"])

    def test_a_repeat_of_the_second_turns_takes_their_place(self):
        small = {"cells": ["G:code", "D:code-4k", "T:code-4k", "D:code-32k", "T:code-32k"]}
        self.assertEqual(self.run_it(self.PLAN | {"stages": {"depth": self.PLAN["stages"]["depth"] | small}}, chosen=("draft=x",)), 0)
        series, self.out = self.out, self.out.parent / "turns"
        turns = json.loads((ROOT / "results/qwen4-beside-splash/turns.json").read_text()) | {"tokens": 16, "turn_tokens": 4, "free_disk_gib": 0}
        self.assertEqual(self.run_it(turns, chosen=("draft=x",)), 0)
        rows, processes = versus_report.joined_turns(argparse.Namespace(turns=self.out), *versus_report.read(series))
        found = versus_report.reduce(rows, processes, self.PLAN, None, BETS)
        gaps = {group: versus_charts.points(found["counted"], "first-token", group)[1] for group in ("second-turn", "length-long")}
        self.assertEqual(gaps["second-turn"], [])
        turn = versus_charts.points(found["counted"], "first-token", "second-turn")[0]
        self.assertEqual([side["visits"] for prompt in turn.values() for side in prompt.values()], [8, 8, 4, 4])
        long = versus_charts.points(found["counted"], "first-token", "length-long")[0]
        self.assertEqual([long["code-4k"][arm]["visits"] for arm in ("splash", "lwie")], [4, 4])  # Those of the series alone
        text = "\n".join(versus_report.second_turns(found))
        self.assertIn("before the repeat", text)

    def test_a_text_to_rewrite_is_made_again_after_another_prompt(self):
        plan = self.PLAN | {"stages": {"repeat": self.PLAN["stages"]["repeat"] | {"processes": ["splash", "lwie"]}}}
        self.assertEqual(self.run_it(plan, chosen=("draft=x",), slow={2}), 0)  # After the warm-up and the first text
        rows = [row for row in versus.lines(self.out / "visits.jsonl") if row["process"] == "repeat-splash-1" and row["round"] not in ("check", "warm-up")]
        self.assertEqual([(row["series"], row["prompt"], row["round"]) for row in rows[2:5]], [("E", "edit-prose", 0), ("G", "code", "again"), ("E", "edit-prose", 0)])

    def test_a_whole_prompt_with_cached_tokens_stops_the_run(self):
        self.assertEqual(self.run_it(self.PLAN, chosen=("draft=x",), STUB_CACHED="600"), 2)

    def test_a_request_is_timed_for_the_same_tokens_in_both_engines(self):
        row = {"short": True, "tok_s": 100.0, "ttft_s": 0.5, "request_s": 5.0, "series": "D"}
        self.assertEqual(versus_report.as_whole(row, 1024), row | {"request_s": 0.5 + 10.23, "computed": True})
        for other in ({"short": False}, {"series": "E"}, {"series": "T"}):
            self.assertEqual(versus_report.as_whole(row | other, 1024), row | other)

    def test_no_setting_but_the_draft_is_changed(self):
        self.assertEqual(self.run_it(self.PLAN), 2)


class Runs(unittest.TestCase):
    """The runner against stand-ins that listen on real sockets."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "run"

    def rows(self, name):
        return versus.lines(self.out / name)

    def test_both_engines_run_in_turn_and_the_report_comes_out_whole(self):
        rates = {"splash": 4000, "lwie": 1000}
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, rates), 0)
        ends = [row for row in self.rows("processes.jsonl") if row["event"] == "end"]
        self.assertEqual([row["engine"] for row in ends], ["splash", "lwie", "lwie", "splash", "splash", "lwie"])
        self.assertEqual([row["checked"] for row in ends], [[], [], None, None, None, None])
        visits = self.rows("visits.jsonl")
        # Two checks for each engine, a warm-up for each process, and the plan.
        self.assertEqual(len(visits), 4 + 6 + 4 * 4 + 2)
        self.assertTrue(all("seed" not in json.loads(row["request_body"]) for row in visits))
        self.assertTrue(all(row["result"]["seed"] for row in visits if row["engine"] == "lwie"))
        # A second call finds everything done.
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, rates), 0)
        self.assertEqual(len(self.rows("visits.jsonl")), len(visits))
        to = self.out.parent / "report"
        plan = self.out / "plan.json"
        about = self.out.parent / "about.md"
        about.write_text("What this run measured.\n")
        code = versus.main(["report", str(self.out), "--plan", str(plan), "--bets", str(FOLDER / "bets.json"), "--to", str(to), "--about", str(about)])
        self.assertEqual(code, 1)  # The stand-in for LWIE is the slower one
        self.assertIn("| depth-lwie-1 | LWIE | 281 | 281 | 281 |", (to / "report.md").read_text())
        self.assertTrue(all(row["wired_peak_bytes"] == 0 for row in versus_report.read(self.out)[0]))
        text = (to / "README.md").read_text()
        for name in ("README.md", "report.md"):
            self.assertIn("\n\nWhat this run measured.\n\n", (to / name).read_text())
        published = (to / "processes.jsonl").read_text()
        self.assertEqual(len(published.splitlines()), len(self.rows("processes.jsonl")))
        for private in ("busiest", "disturbing", "engines", "vm_stat", "/Users/", str(self.out)):
            self.assertNotIn(private, published)
        self.assertIn("| depth-lwie-1 | LWIE |", text)
        self.assertIn("| 8265 |", text)
        self.assertEqual(len((to / "visits.tsv").read_text().splitlines()), len(visits) + 1)

    def test_a_wide_interval_gets_blocks_up_to_the_limit(self):
        rates = {"splash": 4000, "lwie": 1000}
        rule = limits(0) | {"blocks": [["splash", "lwie", "lwie", "splash"], ["lwie", "splash", "splash", "lwie"]]}
        plan = SMALL | {"extension": rule, "stages": {"main": SMALL["stages"]["main"]}}
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates), 0)
        ends = [row["process"] for row in self.rows("processes.jsonl") if row["event"] == "end"]
        self.assertEqual(ends[4:], ["extra1-splash-1", "extra1-lwie-1", "extra1-lwie-2", "extra1-splash-2", "extra2-lwie-1", "extra2-splash-1", "extra2-splash-2", "extra2-lwie-2"])
        self.assertEqual([row["wide"] for row in self.rows("extension.jsonl")], [["code"], ["code"]])
        count = len(self.rows("visits.jsonl"))
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates), 0)
        self.assertEqual((len(self.rows("visits.jsonl")), len(self.rows("extension.jsonl"))), (count, 2))
        rows, own = versus_report.read(self.out)
        found = versus_report.reduce(rows, own, plan, None, BETS, versus_report.extension(self.out))
        self.assertEqual(found["main"]["L", "code"]["tok_s"]["lwie"]["visits"], 12)
        self.assertEqual(found["main"]["G", "code"]["tok_s"]["lwie"]["visits"], 4)
        self.assertIn("**It is still too wide at the limit**", versus_report.write(found, "T"))

    def test_the_first_processes_run_alone_and_a_later_call_makes_the_rest(self):
        plan = SMALL | {"extension": limits(1e9) | {"blocks": [["splash", "lwie"]]}, "stages": {"main": SMALL["stages"]["main"]}}
        rates = {"splash": 4000, "lwie": 1000}
        ends = lambda: [row["process"] for row in self.rows("processes.jsonl") if row["event"] == "end"]  # noqa: E731
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates, first=2), 0)
        self.assertEqual((ends(), self.rows("extension.jsonl")), (["main-splash-1", "main-lwie-1"], []))
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates), 0)
        self.assertEqual((ends()[2:], len(self.rows("extension.jsonl"))), (["main-lwie-2", "main-splash-2"], 1))

    def test_a_narrow_interval_adds_nothing(self):
        plan = SMALL | {"extension": limits(1e9) | {"blocks": [["splash", "lwie"]]}, "stages": {"main": SMALL["stages"]["main"]}}
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, {"splash": 4000, "lwie": 1000}), 0)
        self.assertEqual([row["wide"] for row in self.rows("extension.jsonl")], [[]])
        self.assertEqual(sum(row["event"] == "end" for row in self.rows("processes.jsonl")), 4)

    STARTS = SMALL | {
        "uses_texts": PLAN["uses_texts"],
        "stages": {"start": {"processes": ["splash", "lwie", "lwie-uses", "lwie-uses", "lwie", "splash"], "cells": ["L:code", "L:prose"], "rounds": 1, "rotate": True, "fresh": True}},
    }

    def test_only_the_second_figure_loads_the_file_and_nothing_measured_reaches_it(self):
        rates = {"splash": 4000, "lwie": 1000}
        prompts = PROMPTS | {"prose": "c"}
        self.assertEqual(stub_engines.run(self.out, self.STARTS, prompts, rates), 0)
        frozen = self.out.parent / "stubs/uses"
        self.assertEqual(frozen.read_text(), "The frozen file")  # The stand-in writes to the file that it is given
        ends = {row["process"]: row for row in self.rows("processes.jsonl") if row["event"] == "end"}
        files = {name: versus.uses_in(row["started"]["status"]) for name, row in ends.items() if row["engine"] == "lwie"}
        self.assertEqual([name for name, file in files.items() if file], ["start-lwie-uses-1", "start-lwie-uses-2"])
        self.assertEqual(len(set(files.values())), 3)
        visits = self.rows("visits.jsonl")
        self.assertEqual([row["prompt"] for row in visits], ["code", "prose"] * 3 + ["prose", "code"] * 3)
        rows, own = versus_report.read(self.out)
        found = versus_report.reduce(rows, own, self.STARTS | {"stages": self.STARTS["stages"] | {"main": SMALL["stages"]["main"]}}, None, BETS)
        self.assertEqual(found["main"], {})  # The figures of the acceptance hold none of these visits
        self.assertEqual({arm: len(values) for arm, values in found["start"]["first_tok_s"].items()}, {"splash": 2, "lwie": 2, "lwie-uses": 2})
        text = versus_report.write(found, "T")
        self.assertIn("**LWIE has two figures.**", text)
        nothing = copy.deepcopy(found)
        nothing["start"] = versus_report.starts([], [])
        self.assertIn("was planned and has not run", versus_report.write(nothing, "T"))
        self.assertIn("| Figure | With the file less without |", text)

    def test_requests_that_repeat_their_text_stay_apart(self):
        stage = {"processes": ["splash", "lwie", "splash-all", "splash-all", "lwie", "splash"], "cells": ["E:edit", "EG:edit"], "rounds": 2, "rotate": True}
        plan = SMALL | {"stages": {"main": SMALL["stages"]["main"], "repeat": stage}}
        rates = {"splash": 4000, "lwie": 1000}
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates), 2)  # Before any engine starts
        self.assertEqual(self.rows("processes.jsonl"), [])
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS | {"edit": "d"}, rates), 0)
        for row in self.rows("visits.jsonl"):
            body = json.loads(row["request_body"])
            self.assertEqual("chat_template_kwargs" in body, row["stage"] == "repeat")
            self.assertEqual(body.get("temperature"), 0 if row["series"] in ("G", "EG") else None)
        rows, processes = versus_report.read(self.out)
        found = versus_report.reduce(rows, processes, plan, None, BETS)
        self.assertEqual({key[1] for key in found["main"]}, {"code"})
        for name in ("cells", "wide"):  # The two settings of Splash are never pooled
            self.assertEqual([found["repeat"][name]["EG", "edit"]["tok_s"][engine]["visits"] for engine in ("lwie", "splash")], [4, 4])
        rows = {row["process"]: row["started"]["status"]["verify_rows"] for row in self.rows("processes.jsonl") if row["event"] == "end" and row["engine"] == "splash"}
        self.assertEqual({name for name, value in rows.items() if value == "all"}, {"repeat-splash-all-1", "repeat-splash-all-2"})
        text = versus_report.write(found, "T")
        self.assertIn("LWIE kept 4 copied tokens in the median reply.", text)
        self.assertIn("Visits to each request: LWIE 4 in 2 processes, Splash as launched 4 in 2 processes, Splash with `--verify-rows all` 4 in 2 processes.", text)
        before, _, after = text.partition("## Replies that repeat the request")
        self.assertNotIn("`edit`", before)
        self.assertIn("| E `edit` |", after)

    def test_the_default_load_has_no_setting_and_stays_out_of_the_comparison(self):
        stage = {"processes": ["lwie", "lwie-default", "lwie-default", "lwie"], "cells": ["S:code", "S:code-32k"], "rounds": 1, "rotate": False}
        plan = self.STARTS | {"stages": {"main": SMALL["stages"]["main"], "shipped": stage}}
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, {"splash": 4000, "lwie": 1000}, chosen=("prefix_snapshots=0", "draft=/draft")), 0)
        loads = {row["process"]: row["started"]["status"]["model"]["device"]["settings"] for row in self.rows("processes.jsonl") if row["event"] == "end" and row["stage"] == "shipped"}
        self.assertEqual(loads["shipped-lwie-default-1"], {"draft": "/draft"})
        self.assertEqual(loads["shipped-lwie-1"], {"prefix_snapshots": 0, "expert_uses": "off", "draft": "/draft"})
        files = [versus.uses_in(row["started"]["status"]) for row in self.rows("processes.jsonl") if row["event"] == "end" and "default" in row["process"]]
        self.assertEqual((len(set(files)), None in files), (2, False))  # Each process keeps its own, which no other fills
        own = [row for row in self.rows("visits.jsonl") if row["stage"] == "shipped"]
        self.assertEqual([row["prompt"] for row in own], ["code", "code", "code-32k"] * 4)  # A warm-up and the cells, without another check
        bodies = [json.loads(row["request_body"]) for row in self.rows("visits.jsonl")]
        self.assertEqual({body.get("seed") for body, row in zip(bodies, self.rows("visits.jsonl"), strict=True) if row["stage"] == "main"}, {None})
        rows, processes = versus_report.read(self.out)
        found = versus_report.reduce(rows, processes, plan, None, BETS)
        self.assertEqual(found["main"]["G", "code"]["tok_s"]["lwie"]["visits"], 4)
        self.assertEqual(found["shipped"]["same"], {"code": (2, 2), "code-32k": (2, 2)})
        self.assertIn("0 of 12 visits found cached prompt tokens, as they should.", versus_report.write(found, "T"))
        self.assertEqual(stub_engines.run(self.out.parent / "other/run", plan, PROMPTS, {"splash": 4000, "lwie": 1000}, chosen=()), 2)  # Both loads would be the same
        shared = self.out.parent / "shared/run"
        alone = plan | {"stages": {"shipped": stage | {"processes": ["lwie-default", "lwie"]}}}
        self.assertEqual(stub_engines.run(shared, alone, PROMPTS, {"splash": 4000, "lwie": 1000}, STUB_USES="/its/own"), 2)
        self.assertIn("/its/own", versus.lines(shared / "processes.jsonl")[-1]["reason"])

    def test_a_file_in_the_main_figure_stops_the_run(self):
        """Also one that the engine chose by itself, with and without a second figure."""
        for uses in (True, False):
            out = self.out / str(uses)
            self.assertEqual(stub_engines.run(out / "run", SMALL | {"uses_texts": PLAN["uses_texts"]}, PROMPTS, {"splash": 4000, "lwie": 1000}, uses=uses, STUB_USES="/its/own"), 2)
            self.assertIn("/its/own", versus.lines(out / "run/processes.jsonl")[-1]["reason"])

    def test_the_second_figure_needs_its_file(self):
        with mock.patch("sys.stderr", new_callable=io.StringIO) as errors, mock.patch("sys.stdout", new_callable=io.StringIO) as shown:
            self.assertEqual(stub_engines.run(self.out, self.STARTS, PROMPTS | {"prose": "c"}, {"splash": 4000, "lwie": 1000}, uses=False), 2)
        self.assertIn("needs --uses FILE", errors.getvalue() + shown.getvalue())
        self.assertEqual(self.rows("processes.jsonl"), [])

    def test_a_file_that_the_engine_cannot_use_stops_the_run(self):
        self.assertEqual(stub_engines.run(self.out, self.STARTS, PROMPTS | {"prose": "c"}, {"splash": 4000, "lwie": 1000}, STUB_REFUSES="1"), 2)
        last = self.rows("processes.jsonl")[-1]
        self.assertEqual((last["process"], last["event"]), ("start-lwie-uses-1", "failed"))
        self.assertIn("does not hold the uses", last["reason"])
        silent = self.out.parent / "silent/run"  # An engine that says nothing, but fills its store by no expert
        self.assertEqual(stub_engines.run(silent, self.STARTS, PROMPTS | {"prose": "c"}, {"splash": 4000, "lwie": 1000}, STUB_REMEMBERS="0"), 2)
        self.assertIn("reports 0 experts", versus.lines(silent / "processes.jsonl")[-1]["reason"])

    def test_the_file_sees_the_texts_of_the_plan_and_no_other(self):
        folder = self.out.parent / "records"
        plan = self.out.parent / "plan.json"
        lines = {"a": "1 2 3", "b": "4 5 6"}
        known = {name: {"prompt": len(name), "first_4000_sha256": hashlib.sha256(line.encode()).hexdigest()} for name, line in lines.items()}
        plan.write_text(json.dumps({"uses_texts": known}))
        folder.mkdir()
        program = stub_engines.script(self.out.parent / "expert_store", '#!/bin/sh\n[ "$1" = uses ] && [ "$3" = /model ] && [ "$6" = 1,1 ] && echo made > "$2"\n')
        file = self.out.parent / "uses"
        command = ["uses", str(file), "--plan", str(plan), "--program", str(program), "--model", "/model", "--records", str(folder)]
        for text in ("1 2 3\n7 8 9\n", "1 2 3\n"):  # A text of its own, and one that is missing
            (folder / "sequences.txt").write_text(text)
            self.assertEqual(versus.main(command), 2)
            self.assertFalse(file.exists())
        (folder / "sequences.txt").write_text("4 5 6\n1 2 3\n")
        with mock.patch.object(versus.subprocess, "run", wraps=versus.subprocess.run) as called:
            self.assertEqual(versus.main(command), 0)
            self.assertEqual(called.call_args.args[0][-1], "1,1")
        versus.frozen(file, {"uses_texts": known})
        file.write_text("changed")
        with self.assertRaises(versus.Refused):
            versus.frozen(file, {"uses_texts": known})

    def test_a_load_without_the_draft_stops_the_run(self):
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, {"splash": 4000, "lwie": 1000}, STUB_NO_DRAFT="1"), 2)
        self.assertIn("without its draft model: no folder dflash2", self.rows("processes.jsonl")[-1]["reason"])

    def test_a_load_with_the_slower_step_is_loaded_again(self):
        slow = Path(self.out.parent) / "slow"
        slow.write_text("2")
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, {"splash": 4000, "lwie": 1000}, STUB_SLOW=str(slow)), 0)
        failed = [row for row in self.rows("processes.jsonl") if row["event"] == "failed"]
        self.assertEqual([row["process"] for row in failed], ["main-lwie-1", "main-lwie-1~2"])
        self.assertIn("host_step and not spin: the kernel saw no write", failed[0]["reason"])
        self.assertFalse({row["process"] for row in self.rows("visits.jsonl")} & {row["process"] for row in failed})
        # Every try starts behind Splash, as the plan has it
        starts = [(row["process"], row["after"]) for row in self.rows("processes.jsonl") if row["event"] == "start"]
        self.assertEqual(starts[1:7], [("main-lwie-1", "splash"), ("main-discarded-splash-1", "lwie"), ("main-lwie-1~2", "splash"), ("main-discarded-splash-1~2", "lwie"), ("main-lwie-1~3", "splash"), ("main-lwie-2", "lwie")])

    def test_a_step_that_stays_slow_or_unnamed_stops_the_run(self):
        slow = Path(self.out.parent) / "slow"
        slow.write_text("9")
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, {"splash": 4000, "lwie": 1000}, STUB_SLOW=str(slow)), 2)
        self.assertEqual(sum(row["event"] == "failed" for row in self.rows("processes.jsonl")), 3)
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, {"splash": 4000, "lwie": 1000}, STUB_OLD="1"), 2)
        self.assertEqual(sum(row["event"] == "failed" for row in self.rows("processes.jsonl")), 4)

    def test_a_visit_without_a_steady_mac_is_left_out_and_made_again(self):
        plan = SMALL | {"testbed": True}
        rates = {"splash": 4000, "lwie": 1000}
        self.assertEqual(steadily(self.out, plan, PROMPTS, rates, slow={1}), 0)
        rows, own = versus_report.read(self.out)
        self.assertEqual([row["round"] for row in rows if "not steady" in row["left_out"]], [0])
        self.assertEqual(sum(versus_report.counts(row) for row in rows), 4 * 4 + 2)
        found = versus_report.reduce(rows, own, plan, None, BETS)
        (key, one), = found["steadiness"].items()
        self.assertEqual((key, one["refused"]), (("main", "G", "code"), {"lwie": 0, "splash": 1}))
        self.assertEqual([one["tok_s"][side]["splash"]["visits"] for side in ("without", "with")], [4, 5])
        text = versus_report.write(found, "T")
        self.assertIn("the Mac was not steady: the GPU ran at 1400 of 1620 MHz", text)
        self.assertIn("| main, G `code` | 0 | 1 | Tokens/s |", text)

    def test_an_unsteady_visit_with_another_fault_is_never_counted(self):
        found = [versus_report.facts(visit("lwie", "main-lwie-1", problems=problems)) for problems in ([], [versus_report.NOT_STEADY + "a; b"], [versus_report.NOT_STEADY + "a", "cached prompt tokens"])]
        self.assertEqual([row["refused"] for row in found], [False, True, False])

    def test_a_run_without_new_texts_left_stops_with_a_reason(self):
        plan = SMALL | {"testbed": True, "new_texts": {"code-64": 64}, "stages": {"depth": {"processes": ["splash"], "cells": ["G:code", "D:code-64"], "rounds": 1, "rotate": False, "new_texts": True}}}
        with mock.patch.object(versus, "wanted", lambda _: {"code-64": (64, 1)}):
            self.assertEqual(steadily(self.out, plan, {"code": "x"}, {"splash": 4000, "lwie": 1000}, slow={1}), 2)
        self.assertIn("No new text of code-64 is left after 1", self.rows("processes.jsonl")[-1]["reason"])

    def test_refused_visits_that_took_the_spare_texts_get_more_of_that_length(self):
        plan = SMALL | {"testbed": True, "new_texts": {"code-64": 64, "code-4k": 4000}, "stages": {"depth": {"processes": ["splash"], "cells": ["D:code-64", "D:code-4k"], "rounds": 1, "rotate": False, "new_texts": True}}}
        args = mock.Mock(out=self.out)
        self.assertEqual(versus.lacking(args, plan), versus.wanted(plan))
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / versus.TEXTS).write_text(json.dumps({"code-64": ["a"] * 7, "code-4k": ["b"] * 7}))
        read = [{"stage": "depth", "round": 0, "series": "D", "prompt": "code-64"}] * 3 + [{"stage": "depth", "round": 0, "series": "D", "prompt": "code-4k"}]
        (self.out / "visits.jsonl").write_text("".join(json.dumps(row) + "\n" for row in read))
        self.assertEqual(versus.lacking(args, plan), {"code-64": (64, 3 + 2 * versus.SPARES)})

    def test_a_first_long_visit_without_a_steady_mac_is_left_out_and_not_made_again(self):
        plan = SMALL | {"testbed": True, "new_texts": {"code-32k": 32000}, "stages": {"depth": {"warm_up": "D:code-32k", "processes": ["splash"], "cells": ["G:code"], "rounds": 1, "rotate": False, "new_texts": True}}}
        self.assertEqual(steadily(self.out, plan, PROMPTS, {"splash": 4000, "lwie": 1000}, slow={0}), 0)
        rows, _ = versus_report.read(self.out)
        self.assertEqual([(row["prompt"], bool(row["left_out"])) for row in rows if row["round"] != "check"], [("code-32k", True), ("code", False)])
        self.assertEqual(versus_report.first_long(rows), [])

    def test_a_mac_that_stays_slow_stops_the_run(self):
        self.assertEqual(steadily(self.out, SMALL | {"testbed": True}, PROMPTS, {"splash": 4000, "lwie": 1000}, slow=range(99)), 2)
        self.assertEqual(len(self.rows("verdicts.jsonl")), versus.TRIES)

    def test_a_first_reply_without_a_steady_mac_needs_a_new_process(self):
        plan = SMALL | {"testbed": True, "stages": {"start": {"processes": ["lwie"], "cells": ["L:code"], "rounds": 1, "rotate": True, "fresh": True}}}
        self.assertEqual(steadily(self.out, plan, PROMPTS, {"splash": 4000, "lwie": 1000}, slow={0}), 0)
        self.assertEqual([(row["process"], row["event"]) for row in self.rows("processes.jsonl")], [("start-lwie-1", "start"), ("start-lwie-1", "failed"), ("start-lwie-1~2", "start"), ("start-lwie-1~2", "end")])

    def test_a_discarded_process_gives_the_first_one_its_predecessor(self):
        plan = SMALL | {"stages": {name: {"behind": "splash", **stage} for name, stage in SMALL["stages"].items()}}
        rates = {"splash": 4000, "lwie": 1000}
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates, STUB_SEED="fixed"), 2)  # The first LWIE stops it
        self.assertEqual(stub_engines.run(self.out, plan, PROMPTS, rates), 0)
        starts = [row for row in self.rows("processes.jsonl") if row["event"] == "start"]
        self.assertEqual([row["process"] for row in starts], [
            "main-discarded-splash-1", "main-splash-1", "main-lwie-1",
            "main-discarded-splash-1~2", "main-lwie-1~2", "main-lwie-2", "main-splash-2",  # The second call begins behind the same engine
            "depth-splash-1", "depth-lwie-1",
        ])
        self.assertEqual([row["after"] for row in starts], [None, "splash", "splash", None, "splash", "lwie", "lwie", "splash", "splash"])
        rows, own = versus_report.read(self.out)
        self.assertEqual({row["round"] for row in rows if "discarded" in row["process"]} - {"check"}, {"discarded"})
        found = versus_report.reduce(rows, own, plan, None, BETS)
        self.assertEqual([found["main"]["L", "code"]["tok_s"][engine]["processes"] for engine in versus_report.NAMES], [2, 2])
        self.assertIn("| Splash | – | – | – |", versus_report.write(found, "T"))

    def test_a_file_stops_the_run_between_two_processes(self):
        self.out.mkdir(parents=True)
        (self.out / "stop").touch()
        rates = {"splash": 4000, "lwie": 1000}
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, rates), 2)
        self.assertEqual(self.rows("processes.jsonl"), [])
        (self.out / "stop").unlink()
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, rates), 0)

    def test_a_smaller_store_of_splash_stops_the_run(self):
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, {"splash": 4000, "lwie": 1000}, STUB_SLOTS="5637"), 2)
        self.assertIn("5637", self.rows("processes.jsonl")[-1]["reason"])
        self.assertEqual(self.rows("visits.jsonl"), [])

    def test_a_fixed_seed_stops_the_run_and_a_new_call_continues_it(self):
        rates = {"splash": 4000, "lwie": 1000}
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, rates, STUB_SEED="fixed"), 2)
        self.assertEqual([row["event"] for row in self.rows("processes.jsonl")], ["start", "end", "start", "failed"])
        self.assertEqual(stub_engines.run(self.out, SMALL, PROMPTS, rates), 0)
        rows, own = versus_report.read(self.out)
        self.assertIn("main-lwie-1~2", {row["process"] for row in own})
        self.assertEqual({row["left_out"] for row in rows if row["process"] == "main-lwie-1"}, {"unfinished process"})


if __name__ == "__main__":
    unittest.main()

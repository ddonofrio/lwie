import argparse
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import splash


def line(event):
    return b"data: " + json.dumps(event).encode() + b"\n"


def delta(**fields):
    return {"choices": [{"delta": fields, "finish_reason": None}]}


class Stream(unittest.TestCase):
    def read(self, events, times):
        clock = iter(times)
        return splash.read_stream(events, lambda: next(clock))

    def test_reasoning_and_answer_both_count_as_output(self):
        seen = self.read(
            [
                line(delta(role="assistant", content="")),
                b"\n",
                line(delta(reasoning_content="think")),
                line(delta(content="answer")),
                line({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": {"cache_n": 0}}),
                line({"choices": [], "usage": {"completion_tokens": 9}, "metrics": {"a": 1}}),
                b"data: [DONE]\n",
            ],
            [10, 20, 30, 40, 50],
        )
        self.assertEqual(seen["emissions"], [[20, 5], [30, 6]])
        self.assertEqual((seen["reasoning"], seen["text"]), ("think", "answer"))
        self.assertEqual(seen["finish"], "length")
        self.assertEqual(seen["usage"], {"completion_tokens": 9})
        self.assertEqual(seen["timings"], {"cache_n": 0})
        self.assertEqual(seen["metrics"], {"a": 1})

    def test_server_error_is_kept(self):
        self.assertEqual(self.read([line({"error": {"message": "full"}})], [1])["error"], {"message": "full"})


class Prompts(unittest.TestCase):
    """The frozen prompts, against a server that counts a token for each character."""

    def write(self, folder, text, **own):
        (folder / "source").mkdir(exist_ok=True)
        (folder / "source/a.rs").write_text(text)
        args = argparse.Namespace(**{"out": folder / "new.json", "source": [folder / "source"], "lengths": [2000], "keep": None} | own)
        count = lambda path, body=None: {"data": [{"id": "m"}]} if body is None else {"input_tokens": len(body["messages"][0]["content"])}  # noqa: E731
        with mock.patch.object(splash, "call", side_effect=count):
            splash.write_prompts(args)
        return json.loads((folder / "new.json").read_text())

    def test_added_lengths_keep_the_prompts_and_their_text(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            old = self.write(folder, "x" * 9000)
            self.assertEqual(len(old["code-2k"]), 2000)
            kept = folder / "kept.json"
            kept.write_text(json.dumps(old))
            new = self.write(folder, "x" * 9000, lengths=[1000, 5000], keep=kept)
            self.assertEqual({key: new[key] for key in old}, old)
            self.assertEqual([len(new[key]) for key in ("code-1k", "code-5k")], [1000, 5000])
            for text, lengths in (("y" * 9000, [5000]), ("x" * 9000, [2000])):  # Another source, and a length that exists
                with self.assertRaises(SystemExit):
                    self.write(folder, text, lengths=lengths, keep=kept)


class Reduction(unittest.TestCase):
    def test_client_rate_counts_intervals(self):
        got = splash.endpoints(1_000, 501_001_000, 10_501_001_000, 10_601_001_000, 1001)
        self.assertAlmostEqual(got["ttft_s"], 0.501)
        self.assertAlmostEqual(got["tok_s"], 100.0)
        self.assertAlmostEqual(got["request_s"], 10.601)

    def test_a_single_emission_has_no_rate(self):
        self.assertIsNone(splash.endpoints(0, 5, 5, 6, 1)["tok_s"])

    def test_run_count_follows_the_ticket(self):
        self.assertEqual(splash.run_count(1.0), 25)
        self.assertEqual(splash.run_count(0.1), 8)

    def test_cached_tokens_reject_a_visit(self):
        good = {
            "error": None,
            "usage": {"prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 1024},
            "timings": {"cache_n": 0},
            "metrics": {"cache": {"deduplicated_tokens": 0}},
        }
        self.assertEqual(splash.problems(good, 1024), [])
        good["timings"]["cache_n"] = 32
        self.assertEqual(splash.problems(good, 1024), ["cached prompt tokens"])
        good["usage"]["completion_tokens"] = 1000
        self.assertIn("1000 output tokens", splash.problems(good, 1024))

    def test_lwied_reports_cached_tokens_in_its_usage_only(self):
        visit = {"error": None, "usage": {"prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 9}, "timings": {}, "metrics": {}}
        self.assertEqual(splash.problems(visit, 9, splash=False), [])
        self.assertEqual(splash.problems(visit, 9), ["cached prompt tokens"])
        visit["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        self.assertEqual(splash.problems(visit, 9, splash=False), ["cached prompt tokens"])

    def test_rounds_rotate_every_cell_through_every_place(self):
        cells = ["a", "b", "c", "d"]
        rounds = [splash.rotated(cells, number) for number in range(4)]
        for place in range(4):
            self.assertEqual({r[place] for r in rounds}, set(cells))


class Sampling(unittest.TestCase):
    def visit(self, sampler):
        reply = io.BytesIO(line(delta(content="a")) + line({"choices": [], "usage": {"completion_tokens": 1}}))
        started = mock.Mock(rows=[[1, 5, 7], [2, 6, 7]], slow=[{"metal": {"current_bytes": 9}}])
        with (
            mock.patch.object(splash, "host", return_value={}),
            mock.patch.object(splash.OPENER, "open", return_value=reply),
            mock.patch.object(splash, "Sampler", return_value=started) as made,
        ):
            return splash.visit("m", [1, 2], "G", "code", "text", 1, sampler), made.call_count

    def test_a_sampled_visit_records_its_peaks(self):
        record, made = self.visit(True)
        self.assertEqual((made, record["sampler"]), (1, True))
        self.assertEqual((record["peak_footprint_bytes"], record["peak_metal_bytes"]), (13, 9))

    def test_an_unsampled_visit_starts_no_sampler_and_has_no_peaks(self):
        record, made = self.visit(False)
        self.assertEqual((made, record["sampler"], record["footprints"], record["slow"]), (0, False, [], []))
        self.assertEqual((record["peak_footprint_bytes"], record["peak_metal_bytes"]), (None, None))
        self.assertEqual(record["text"], "a")

    def test_the_sampler_asks_lwied_for_no_status(self):
        sampler = splash.Sampler([1, 2], splash=False)
        with (
            mock.patch.object(splash, "usage", side_effect=lambda pid: sampler.done.set() or {"phys_footprint": pid}),
            mock.patch.object(splash, "call") as called,
            mock.patch.object(splash, "shell", return_value="used = 0"),
        ):
            sampler.run()
        self.assertEqual((sampler.rows[0][1:], sampler.slow[0]["swap"], called.call_count), ([1, 2], "used = 0", 0))

    def test_alternation_is_balanced_for_order(self):
        turns = [splash.sampled("alternate", number) for number in range(16)]
        self.assertEqual(turns[:4], [True, False, False, True])
        places = {kind: sum(n for n, on in enumerate(turns) if on is kind) for kind in (True, False)}
        self.assertEqual((sum(turns), places[True]), (8, places[False]))
        self.assertTrue(splash.sampled("alternate", "warm-up"))
        self.assertEqual({splash.sampled("off", n) for n in range(4)}, {False})
        self.assertEqual({splash.sampled("on", n) for n in range(4)}, {True})


if __name__ == "__main__":
    unittest.main()

import json
import unittest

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

    def test_rounds_rotate_every_cell_through_every_place(self):
        cells = ["a", "b", "c", "d"]
        rounds = [splash.rotated(cells, number) for number in range(4)]
        for place in range(4):
            self.assertEqual({r[place] for r in rounds}, set(cells))


if __name__ == "__main__":
    unittest.main()

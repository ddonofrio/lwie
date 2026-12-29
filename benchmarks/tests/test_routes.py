import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from tools import routes


def line(event):
    return b"data: " + json.dumps(event).encode() + b"\n"


class Routes(unittest.TestCase):
    def test_a_stream_gives_its_ids_and_times(self):
        clock = iter([1.0, 2.0])
        events = [
            line({"choices": [{"text": "a", "finish_reason": None}], "lwie_token_id": 5}),
            b"\n",
            line({"choices": [{"text": "", "finish_reason": None}], "lwie_token_id": 6}),
            line({"choices": [{"text": "", "finish_reason": "stop"}], "lwie_timing": {}}),
            b"data: [DONE]\n",
        ]
        self.assertEqual(routes.read_stream(events, lambda: next(clock)), ([5, 6], [1.0, 2.0], "stop"))

    def test_an_error_in_a_stream_is_raised(self):
        with self.assertRaises(RuntimeError):
            routes.read_stream([line({"error": {"message": "full"}})], lambda: 0)

    def compare(self, control, route):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, rows in (("control", control), ("route", route)):
                paths.append(Path(folder) / name)
                paths[-1].write_text("".join(json.dumps(row) + "\n" for row in rows))
            out = io.StringIO()
            with redirect_stdout(out):
                routes.compare(SimpleNamespace(control=paths[0], routes=paths[1:]))
            return out.getvalue()

    def test_a_stop_token_of_the_program_is_no_difference(self):
        control = [{"prompt": 0, "reply": [1, 2, 3, 248046], "seconds": 2.0}]
        text = self.compare(control, [{"prompt": 0, "reply": [1, 2, 3], "seconds": 4.0}])
        self.assertIn("equal, 3 tokens, 0.50 tokens/s against 1.00 (-50.00%)", text)

    def test_other_or_missing_tokens_fail(self):
        control = [{"prompt": 0, "reply": [1, 2, 3], "seconds": 1.0}]
        for reply in ([1, 9, 3], [1, 2], [1, 2, 3, 4], []):
            with self.subTest(reply=reply), self.assertRaises(SystemExit):
                self.compare(control, [{"prompt": 0, "reply": reply, "seconds": 1.0}])
        with self.assertRaises(SystemExit):
            self.compare(control, [{"prompt": 1, "reply": [1, 2, 3], "seconds": 1.0}])


if __name__ == "__main__":
    unittest.main()

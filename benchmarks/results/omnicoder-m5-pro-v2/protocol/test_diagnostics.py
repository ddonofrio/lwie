"""Exercise the distinct content tasks and exact token boundaries in block D."""

import unittest

from diagnostics import parts, stitch


class DiagnosticsTest(unittest.TestCase):
    def test_context_and_continuation_use_the_same_content_class(self):
        prose, dialogue = (parts(k) for k in ("prose", "conversation"))
        for segments in (prose, dialogue):
            self.assertTrue(segments[0]["text"].startswith("<|im_start|>user\n"))
            self.assertIn("<|im_start|>assistant\n", segments[-1]["text"])
            self.assertNotIn("check(", segments[-1]["text"])
            self.assertGreater(len(segments[1]["text"]), 50000)
        self.assertIn("chapter", prose[-1]["text"])
        self.assertIn("question", dialogue[-1]["text"])
        self.assertGreater(dialogue[1]["text"].count("<|im_start|>user\n"), 100)
        self.assertNotEqual(prose[1], dialogue[1])

    def test_token_cut_keeps_role_and_task(self):
        result, offset, count = stitch([[1], list(range(12000)), [5, 6, 7]])
        self.assertEqual(len(result), 10000)
        self.assertEqual(result[0], 1)
        self.assertEqual(result[-3:], [5, 6, 7])
        self.assertEqual(result[1:-3], list(range(offset, offset + count)))
        with self.assertRaises(ValueError):
            stitch([[1], [9], [2]])


if __name__ == "__main__":
    unittest.main()

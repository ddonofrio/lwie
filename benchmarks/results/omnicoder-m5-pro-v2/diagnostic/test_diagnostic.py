"""Synthetic checks for replay comparison and copy-only score instrumentation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from instrument import insert_once
from verify_replay import comparisons, difference, verify_files
from tools.validate import digest


def observation(visit, ids, data, mtp):
    return dict(visit=visit, mtp_enabled=mtp, requests=[dict(actual_output=len(ids))],
                outputs=[dict(ids=ids, bytes_hex=data.hex())])


class Diagnostic(unittest.TestCase):
    def test_records_the_first_differing_byte_and_length(self):
        self.assertIsNone(difference(b"abc", b"abc"))
        self.assertEqual(difference(b"abc", b"abcd"),
                         {"index": 3, "expected": [97, 98, 99], "actual": [97, 98, 99, 100]})

    def test_replay_same_as_mtp_but_different_from_stock(self):
        visits = ["first", "reset"]
        scored = [observation(v, [1, 3], b"ac", True) for v in visits]
        replayed = [observation(v, [1, 3], b"ac", False) for v in visits]
        rows = comparisons(dict(ids=[1, 2], bytes_hex="6162"), replayed, scored)
        self.assertEqual([r["visit"] for r in rows], visits)
        self.assertTrue(all(r["against_reference_tokens"]["index"] == 1 for r in rows))
        self.assertTrue(all(r["against_reference_bytes"]["index"] == 1 for r in rows))
        self.assertTrue(all(r["against_scored_mtp_tokens"] is None for r in rows))
        self.assertTrue(all(r["against_scored_mtp_bytes"] is None for r in rows))
        with self.assertRaises(ValueError):
            comparisons(dict(ids=[1, 2], bytes_hex="6162"), replayed[:1], scored)

    def test_rejects_tampered_evidence(self):
        with TemporaryDirectory() as root:
            evidence = Path(root) / "stdout.jsonl"
            evidence.write_bytes(b"first\n")
            pins = {evidence.name: digest(evidence)}
            verify_files(Path(root), pins)
            evidence.write_bytes(b"different\n")
            with self.assertRaises(ValueError):
                verify_files(Path(root), pins)

    def test_unique_anchor_required(self):
        self.assertEqual(insert_once("one\ntwo", "one\n", "+\n"), "one\n+\ntwo")
        with self.assertRaises(ValueError):
            insert_once("one\none\n", "one\n", "+\n")
        with self.assertRaises(ValueError):
            insert_once("one\n", "two\n", "+\n")


if __name__ == "__main__":
    unittest.main()

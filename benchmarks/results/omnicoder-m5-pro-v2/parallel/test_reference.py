"""Offline and mocked-launch checks for the parallel reference phase."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.validate import digest, lines, read, write

from reference import reference, verify_references
from shapes import Shape


SHAPE = Shape("fixture", 4, 2048, (1,))
KEY = "code-4-lane1"
HOST = dict(pressure="1", power="Now drawing from 'AC Power'")


def observation(visit, start, bytes_hex="61"):
    resetting = visit == "reset"
    reset = [["reset", start, start + 5, []]] if resetting else []
    trace = reset + [["prompt", start + 6, start + 8, [[0, 4]]]]
    times = [start + 10]
    for token in range(1023):
        at = start + 11 + token * 3
        trace.append(["decode", at, at + 1, [[0, 1]]])
        times.append(at + 2)
    lane = dict(
        request_id="r0", arrival_ns=start, prefill_start_ns=start + 6,
        prefill_end_ns=start + 8, first_token_ns=times[0], last_token_ns=times[-1],
        delivery_end_ns=times[-1] + 1, token_times_ns=times, actual_input=4,
        actual_output=1024, context_capacity=2048, cache_hits=0, occupied_at_first=4,
    )
    return dict(
        visit=visit, batch_start_ns=start, batch_end_ns=times[-1] + 2,
        reset_ns=5 if resetting else 0, load_ns=None if resetting else 8,
        clock_origin="host monotonic", mtp_enabled=False, requests=[lane],
        outputs=[dict(ids=[31] * 1024, bytes_hex=bytes_hex)],
        observed=dict(
            clock="CLOCK_MONOTONIC", decoding="greedy", draft_depth=0, draft_model=None,
            configuration=dict(lookup=False, prefix_reuse=False), generation={}, options={},
            selection="automatic", dispatch=dict(sequences=1, parallel_batches=trace),
        ),
    )


class References(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.work = self.root / "original"
        self.plan = self.work / "preflight" / "plan.json"
        ids = self.work / "source" / "inputs" / "lane.json"
        write(ids, [1, 2, 3, 4])
        self.spec = dict(
            created_at="2026-12-21T00:00:00Z", hardware={}, checks={}, capacity=2048,
            inputs={KEY: dict(input_ids=4, tokens=dict(path="inputs/lane.json", sha256=digest(ids)))},
            cases=[KEY], engine=dict(command=["/pinned/adapter"], libraries=[], options={}),
            model=dict(path="/pinned/model.gguf", sha256="d" * 64), generation={},
            configuration=dict(lookup=False, prefix_reuse=False),
            parent_sha256="a" * 64, pins_sha256="b" * 64, instrumentation_sha256="c" * 64,
        )
        write(self.plan, self.spec)

    def launch(self, fail=False, byte_mismatch=False):
        def simulate(command, folder, timeout):
            self.assertEqual(command, ["/pinned/adapter"])
            self.assertGreater(timeout, 0)
            job = read(folder / "job.json")
            self.assertEqual(job["concurrency"], 1)
            self.assertEqual(job["input_files"], [str((self.work / "source/inputs/lane.json").resolve())])
            (folder / "stderr.txt").write_text("adapter stderr\n")
            write(folder / "rss.json", [])
            write(folder / "stdout.jsonl", observation("first", 120))
            write(folder / "stdout.jsonl",
                  observation("reset", 4000, "62" if byte_mismatch else "61"), "ab")
            return 1 if fail else 0

        with patch("reference.capture", side_effect=simulate), patch(
            "reference.snapshot", side_effect=[
                dict(HOST, monotonic_ns=100), dict(HOST, monotonic_ns=8000),
            ],
        ):
            return reference(self.work, SHAPE, self.spec, KEY, (0, 0), self.plan)

    def test_registered_reference_can_be_reused_then_verified_after_move(self):
        result = self.launch()
        with patch("reference.capture", side_effect=AssertionError("Unexpected second launch")):
            self.assertEqual(reference(self.work, SHAPE, self.spec, KEY, (0, 0), self.plan), result)
        moved = self.root / "restored"
        self.work.rename(moved)
        self.assertEqual(verify_references(moved, SHAPE), {KEY: result})

    def test_failed_attempt_is_preserved_when_next_attempt_succeeds(self):
        with self.assertRaisesRegex(ValueError, "Stock exit"):
            self.launch(fail=True)
        failed_output = self.work / "preflight" / KEY / "stdout.jsonl"
        pinned = digest(failed_output)
        result = self.launch()
        rows = list(lines(self.work / "preflight" / "attempts.jsonl"))
        self.assertEqual([r["status"] for r in rows], ["failed"] * 2 + ["completed"] * 2)
        self.assertNotEqual(rows[0]["attempt"], rows[2]["attempt"])
        self.assertEqual(digest(failed_output), pinned)
        self.assertEqual(verify_references(self.work, SHAPE), {KEY: result})

    def test_unregistered_reference_and_tampered_evidence_are_rejected(self):
        target = self.work / "source/inputs" / f"{KEY}-ref.json"
        write(target, dict(ids=[1] * 1024, bytes_hex="61"))
        with self.assertRaisesRegex(ValueError, "Unregistered reference"):
            self.launch()
        target.unlink()
        self.launch()
        evidence = self.work / "preflight" / KEY / "stderr.txt"
        evidence.write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "Evidence digest"):
            verify_references(self.work, SHAPE)

    def test_byte_divergence_is_recorded_without_publishing_reference(self):
        with self.assertRaisesRegex(ValueError, "Reference divergence"):
            self.launch(byte_mismatch=True)
        rows = list(lines(self.work / "preflight" / "attempts.jsonl"))
        self.assertEqual([r["status"] for r in rows], ["failed", "failed"])
        self.assertFalse((self.work / "source/inputs" / f"{KEY}-ref.json").exists())


if __name__ == "__main__":
    unittest.main()

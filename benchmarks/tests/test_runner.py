import sys
import tempfile
import unittest
from pathlib import Path

from tools.fixture import prepare
from tools.runner import execute, freeze, sample
from tools.validate import Bundle, digest, read, validate, write


class Runner(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        src = self.root / "source"
        prepare(src, small=True)
        self.path = src / "experiment.json"
        m = read(self.path)
        m["synthetic"] = False
        m["protocol"]["clock"] = "CLOCK_MONOTONIC"
        ref = dict(path=sys.executable, sha256=digest(Path(sys.executable)))
        m["model"]["gguf"] = ref
        for e in m["engines"].values():
            e.update(
                binary=ref,
                adapter="test",
                command=[
                    sys.executable,
                    "-c",
                    'import sys;print("adapter exited",file=sys.stderr);sys.exit(1)',
                ],
            )
        write(self.path, m)

    def test_freeze_once_and_adapter_error(self):
        root = self.root / "experiments"
        b = freeze(self.path, root)
        self.assertEqual(freeze(self.path, root).sha, b.sha)
        execute(b)
        rows = validate(Bundle(b.root))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertIn("adapter exited", rows[0]["error"])
        execute(b)
        self.assertEqual(len(validate(b)), 2)
        m = read(self.path)
        m["hypothesis_id"] = "new"
        write(self.path, m)
        with self.assertRaises(ValueError):
            freeze(self.path, root)

    def test_bad_digest(self):
        m = read(self.path)
        m["model"]["gguf"] = dict(m["model"]["gguf"], sha256="0" * 64)
        write(self.path, m)
        b = freeze(self.path, self.root / "experiments")
        with self.assertRaises(ValueError):
            execute(b)

    def test_rss(self):
        import os

        self.assertGreater(sample(os.getpid()), 0)


class DraftAdapter(unittest.TestCase):
    def test_native_step_totals(self):
        from tools.runner import native_counters

        steps = [
            dict(
                depth=4,
                proposed=4,
                accepted=2,
                rejected=2,
                bonus=0,
                fallback=1,
                draft_ns=12,
                verify_ns=21,
            ),
            dict(
                depth=2,
                proposed=2,
                accepted=2,
                rejected=0,
                bonus=0,
                fallback=0,
                draft_ns=9,
                verify_ns=19,
            ),
        ]
        counts = native_counters(steps, 4)
        self.assertEqual(counts["draft_tokens_accepted"], 4)
        self.assertEqual(counts["draft_tokens_proposed"], 6)
        self.assertEqual(counts["verification_steps"], 2)
        self.assertEqual(counts["verification_time_ns"], 40)
        self.assertEqual(counts["fallback_tokens"], 1)
        with self.assertRaises(ValueError):
            native_counters(steps, 0)

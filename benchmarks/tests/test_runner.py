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

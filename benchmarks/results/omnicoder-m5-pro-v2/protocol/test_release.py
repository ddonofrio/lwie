"""Check the evidence boundary independently of accelerator availability."""

import tempfile
import unittest
from pathlib import Path

from release import compress_records, restore_records, traces


class Release(unittest.TestCase):
    def setUp(self):
        scope = tempfile.TemporaryDirectory()
        self.addCleanup(scope.cleanup)
        self.work = Path(scope.name)

    def test_selects_inputs_and_evidence_only(self):
        selected = [
            "source/inputs/code.json",
            "qualification/visits.csv",
            "qualification/inputs/code-10000-lane1.txt",
            "qualification/evidence/01/stdout.jsonl",
            "preflight/code/start.json",
            "experiments/demo/evidence/uid/rss.json",
            "experiments/demo/manifest.sha256",
        ]
        ignored = [
            "model.gguf",
            "experiments/demo/.lock",
            "experiments/demo/runs.jsonl",
            "experiments/demo/summary.json",
            "stock/adapter",
            "qualification.log",
            "unrelated/key.json",
        ]
        for file in selected + ignored:
            path = self.work / file
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        files = traces(self.work, ["demo"])
        self.assertEqual(
            sorted(str(p.relative_to(self.work)) for p in files), sorted(selected)
        )

    def test_jsonl_round_trip(self):
        a, b, c = (self.work / k for k in ("runs.jsonl", "runs.jsonl.gz", "copy.jsonl"))
        a.write_bytes(b'{"x":true}\n{"x":false}\n')
        compress_records(a, b)
        restore_records(b, c)
        self.assertEqual(a.read_bytes(), c.read_bytes())
        with self.assertRaises(FileExistsError):
            restore_records(b, c)


if __name__ == "__main__":
    unittest.main()

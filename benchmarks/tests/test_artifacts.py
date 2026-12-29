import hashlib
import tempfile
import unittest
from pathlib import Path

from tools import artifacts, validate


class Artifacts(unittest.TestCase):
    def test_canonical_bytes(self):
        """Published digests depend on each of these bytes."""
        record = {"z": [1, 2.5, None, True], "a": {"é": "ß\n", "B": -0.0}}
        expected = '{"a":{"B":-0.0,"é":"ß\\n"},"z":[1,2.5,null,true]}\n'.encode()
        self.assertEqual(artifacts.encode(record), expected)
        self.assertEqual(artifacts.parse(expected), record)
        self.assertEqual(
            artifacts.checksum(record), hashlib.sha256(expected).hexdigest()
        )

    def test_refusals(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}'):
            with self.assertRaises(ValueError, msg=raw):
                artifacts.parse(raw)
        with self.assertRaises(ValueError):
            artifacts.encode(float("inf"))

    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "new" / "log.jsonl"
            artifacts.write(path, {"n": 1}, "ab")
            artifacts.write(path, {"n": 2}, "ab")
            self.assertEqual(path.read_bytes(), b'{"n":1}\n{"n":2}\n')
            self.assertEqual(list(artifacts.lines(path)), [{"n": 1}, {"n": 2}])
            path.write_bytes(b'{"n":1}\n{"n":')
            with self.assertRaises(ValueError):
                list(artifacts.lines(path))
            with self.assertRaises(ValueError):
                artifacts.inside(root / "new", "../outside")
            artifacts.write(root / "one.json", {"n": 1})
            sha = hashlib.sha256(b'{"n":1}\n').hexdigest()
            ref = {"path": "one.json", "sha256": sha}
            self.assertEqual(artifacts.checked(root, ref), {"n": 1})
            with self.assertRaises(ValueError):
                artifacts.checked(root, dict(ref, sha256="0" * 64))

    def test_published_studies_find_the_names_in_the_verifier(self):
        names = "checked checksum digest encode inside lines parse read write"
        for name in names.split():
            self.assertIs(getattr(validate, name), getattr(artifacts, name))


if __name__ == "__main__":
    unittest.main()

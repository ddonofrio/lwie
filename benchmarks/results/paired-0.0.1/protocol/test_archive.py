"""Exercise evidence packaging offline with small synthetic files."""

import os
import tempfile
import unittest
from pathlib import Path

import archive


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.release = self.root / "release"
        self.dest = self.root / "restored"
        plan = self.work / "preflight/plan.json"
        run = self.work / "experiments/sample/evidence/r1"
        plan.parent.mkdir(parents=True)
        run.mkdir(parents=True)
        plan.write_bytes(b'{ "rounds": 2 }\n')
        stdout, stderr = run / "stdout.jsonl", run / "stderr.txt"
        stdout.write_bytes(b'{"visit":"first"}\n{"visit":"reset"}\n')
        stderr.write_bytes("elapsed 20 µs\r\n".encode())
        self.members = [plan, stdout, stderr]

    def test_paired_inputs_have_a_narrow_text_allowlist(self):
        for name in [
            "qualification/inputs/code-10000-lane1.txt",
            "qualification/inputs/code-10000-lane2.txt",
            "qualification/visits.csv",
        ]:
            self.assertEqual(archive.member_name(Path(name)), name)
        for name in ["inputs/notes.txt", "qualification/visits2.csv", "visits.csv"]:
            with self.assertRaises(ValueError):
                archive.member_name(Path(name))

    def test_round_trip_preserves_selected_paths_and_bytes(self):
        expected = files(self.work)
        (self.work / "notes.txt").write_text("local notes")
        archive.pack(self.work, self.release, self.members)
        self.work.rename(self.root / "original")
        archive.unpack(self.release, self.dest)
        self.assertEqual(files(self.dest), expected)

    def test_member_order_and_timestamps_produce_identical_releases(self):
        other = self.root / "second"
        archive.pack(self.work, self.release, self.members)
        for path in self.members:
            os.utime(path, (1000000000, 1000000000))
        archive.pack(self.work, other, self.members[::-1])
        self.assertEqual(files(self.release), files(other))

    def test_corrupt_part_fails_verification_before_extraction(self):
        archive.pack(self.work, self.release, self.members)
        (part,) = self.release.glob("traces-*")
        data = bytearray(part.read_bytes())
        data[len(data) // 2] ^= 1
        part.write_bytes(data)
        with self.assertRaises(ValueError):
            archive.unpack(self.release, self.dest)
        self.assertEqual(files(self.dest), {})

    def assert_rejected(self, member):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            with self.assertRaises(ValueError):
                archive.pack(self.work, Path(tmp) / "release", [member])

    def test_private_paths_and_credentials(self):
        log = self.members[-1]
        for text in (
            "model=/Users/example/models/target",
            "runner=/home/example/bin/adapter",
            "OPENAI_API_KEY=synthetic-test-value",
            '{"api_key":"synthetic-test-value"}',
        ):
            with self.subTest(text=text):
                log.write_text(text)
                self.assert_rejected(log)

    def test_unsupported_file_types(self):
        for name in ("weights.gguf", "cert.pem", "private.key"):
            with self.subTest(name=name):
                path = self.work / "preflight" / name
                path.write_bytes(b"fixture")
                self.assert_rejected(path)

    def test_members_stay_inside_work_and_use_direct_paths(self):
        plan = self.members[0]
        outside = self.root / "external.json"
        outside.write_bytes(plan.read_bytes())
        link = plan.with_name("link.json")
        link.symlink_to(plan)
        alias = self.work / "alias"
        alias.symlink_to(plan.parent, target_is_directory=True)
        for member in (
            outside,
            self.work / "../external.json",
            self.work / "preflight/../preflight/plan.json",
            link,
            alias / plan.name,
        ):
            with self.subTest(path=member):
                self.assert_rejected(member)


if __name__ == "__main__":
    unittest.main()

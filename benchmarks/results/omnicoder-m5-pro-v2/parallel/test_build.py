"""Check the shortened parent gate without building or running an adapter."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BUILD = Path(__file__).with_name("build.sh").resolve()
STOCK_REV = "7b923e60af99239b876f33c192b736623ab573cf"


class BuildParent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.work = root / "parent"
        self.child = root / "child"
        self.marker = self.work / "parent-cut.json"
        source = self.work / "source"
        for path in (source, self.child, root / "llama", root / "bin"):
            path.mkdir(parents=True)
        manifest = source / "m5-omnicoder-v2.json"
        manifest.write_text('{"experiment_id":"m5-omnicoder-v2"}\n', encoding="utf-8")
        self.mark = {
            "manifest": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "visits": 48,
            "at": "2026-12-21T12:00:00Z",
            "scope": "short-v1",
        }
        self.env = dict(os.environ, WORK=str(self.work), PARALLEL_WORK=str(self.child),
                        LLAMA=str(root / "llama"), LWIE_SRC=str(root),
                        BENCHPY=str(root / "bin/benchpy"), TEST_PYTHON=sys.executable,
                        PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
        self.env.pop("LWIE_FIRST_PROJECTION_CACHE", None)
        self.env.pop("LWIE_PAIRED_SAMPLING", None)
        self.stub(root / "bin/git", f"""#!/bin/sh
case "$3 $4" in
  'rev-parse HEAD') printf '%s\\n' '{STOCK_REV}' ;;
  'status --porcelain') ;;
  *) exit 92 ;;
esac
""")
        self.stub(root / "bin/benchpy", """#!/bin/sh
if [ "$2" = "-" ]; then
  exec "$TEST_PYTHON" "$@"
fi
if [ "$2" = "-m" ]; then
  printf '%s\n' 'Reached test stage without invoking a compiler'
  exit 73
fi
exit 93
""")

    def stub(self, path, text):
        path.write_text(text, encoding="utf-8")
        path.chmod(0o700)

    def invoke(self):
        return subprocess.run(["/bin/sh", str(BUILD)], env=self.env, cwd=self.work,
                              capture_output=True, text=True, check=False)

    def test_completed_marker_cannot_replace_the_cut(self):
        (self.work / "campaign-complete.json").write_text(json.dumps(self.mark), encoding="utf-8")
        self.assertNotEqual(self.invoke().returncode, 73)

    def test_valid_cut_reaches_tests_without_completed_marker(self):
        self.marker.write_text(json.dumps(self.mark), encoding="utf-8")
        result = self.invoke()
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertIn("Reached test stage", result.stdout)

    def test_rejects_wrong_parent_cut_before_tests(self):
        for changed in (
            {"manifest": "0" * 64}, {"scope": "other"}, {"visits": 0},
            {"visits": True}, {"at": "2026-12-21"},
        ):
            with self.subTest(changed=changed):
                self.marker.write_text(json.dumps(dict(self.mark, **changed)), encoding="utf-8")
                result = self.invoke()
                self.assertNotEqual(result.returncode, 73)
                self.assertIn("parent-cut.json", result.stderr)


if __name__ == "__main__":
    unittest.main()

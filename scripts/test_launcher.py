"""Run the launcher in a copy of its folder with a build script that only writes files."""
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUFFIX = 'dylib' if platform.system() == 'Darwin' else 'so'
PRODUCTS = ['lwie', 'lwied', f'liblwie_module_qwen35.{SUFFIX}', f'liblwie_module_qwen4.{SUFFIX}']


class Launcher(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bin = self.root / 'target/release'
        self.bin.mkdir(parents=True)
        (self.root / 'scripts').mkdir()
        shutil.copy(ROOT / 'lwie', self.root / 'lwie')
        script = '#!/bin/sh\necho build\ncd "$(dirname "$0")/../target/release"\n'
        for name in PRODUCTS:
            script += f"printf '#!/bin/sh\\necho run \"$@\"\\n' > {name}\nchmod +x {name}\n"
        self.write(self.root / 'scripts/build', script)

    def write(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def launch(self):
        done = subprocess.run([self.root / 'lwie', '-m', 'a model'], capture_output=True, text=True, check=True)
        return done.stdout.splitlines()

    def test_a_fresh_checkout_is_built_once(self):
        self.assertEqual(self.launch(), ['build', 'run -m a model'])
        self.assertEqual(self.launch(), ['run -m a model'])

    def test_any_missing_product_is_built(self):
        self.launch()
        for name in PRODUCTS:
            with self.subTest(name):
                (self.bin / name).unlink()
                self.assertEqual(self.launch(), ['build', 'run -m a model'])

    def test_the_build_makes_both_modules(self):
        script = (ROOT / 'scripts/build').read_text()
        for package in ['lwie-cli', 'lwied', 'lwie-module-qwen35', 'lwie-module-qwen4']:
            self.assertIn(f'-p {package} ', script)


if __name__ == '__main__':
    unittest.main()

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import reference_check

PROMPT, LENGTH, VOCABULARY = 5, 30, 40
TOKENS = ' '.join(str(token % VOCABULARY) for token in range(LENGTH))
# Stands in for the example: rows of ones, and logits that depend on the mode.
EXAMPLE = f'''#!{sys.executable}
import os, sys
import numpy as np
_, model, sequence, out = sys.argv[:4]
options = dict(zip(sys.argv[4::2], sys.argv[5::2]))
os.mkdir(out)
logits = np.random.default_rng(0).standard_normal(({LENGTH - PROMPT}, {VOCABULARY})).astype('<f4')
logits[0] *= -1 if options['--key-values'] == 'int8' else 1
logits.tofile(out + '/logits.f32')
open(out + '/sequences.txt', 'w').write(open(sequence).read())
open(out + '/records.txt', 'w').writelines(f'0 {{n}}\\n' for n in range(int(options['--shortest']), {LENGTH}))
for name in ('block-19', 'block-23', 'block-27', 'block-31', 'block-35'):
    np.ones(({LENGTH}, 2048), '<f4').tofile(f'{{out}}/{{name}}.f32')
for name in ('hidden', 'residual'):
    open(f'{{out}}/{{name}}.f32', 'w').close()
'''


class ReferenceCheck(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.binary = self.root / 'example.py'
        self.binary.write_text(EXAMPLE)
        self.binary.chmod(0o755)
        texts = self.root / 'evidence/texts'
        texts.mkdir(parents=True)
        (texts / 'texts.json').write_text(json.dumps([{'name': 'code', 'kind': 'code', 'prompt': PROMPT}]))
        (texts / 'sequences.txt').write_text(TOKENS + '\n')
        logits = np.random.default_rng(0).standard_normal((LENGTH - PROMPT, VOCABULARY)).astype('<f4')
        for route in reference_check.ROUTES:
            splash = self.root / 'evidence' / route / 'code'
            splash.mkdir(parents=True)
            logits.tofile(splash / 'logits.f32')
            (splash / 'sequences.txt').write_text(TOKENS + '\n')
            (splash / 'records.txt').write_text(''.join(f'0 {n}\n' for n in range(PROMPT, LENGTH)))
        rows = np.ones((LENGTH - 10, 5, 2048), '<f4')
        rows[7, 2] = 2
        rows.tofile(self.root / 'evidence/run-1/code/captures.f32')

    def run_check(self, *options):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            reference_check.main([str(self.binary), 'model', str(self.root / 'evidence'), str(self.root / 'out'), *options])
        return out.getvalue()

    def test_scores_both_routes_and_deletes_the_large_files(self):
        out = self.run_check('--reserve', '0')
        exact = json.loads((self.root / 'out/code-f32.json').read_text())
        self.assertEqual(exact['run-4']['same_top'], 1)
        self.assertEqual(exact['blocks_against_run_1']['19']['max'], 0)
        block = exact['blocks_against_run_1']['27']
        self.assertEqual((block['max'], block['worst_position'], block['first_over_10_percent']), (.5, 7, 7))
        int8 = json.loads((self.root / 'out/code-int8.json').read_text())
        self.assertEqual(int8['run-1']['same_top'], 24 / 25)
        self.assertEqual(int8['run-1']['first_different_top'], PROMPT)
        self.assertEqual({path.name for path in (self.root / 'out/code-f32').iterdir()},
                         {'hidden.f32', 'records.txt', 'sequences.txt'})
        # Finished texts are not run again.
        self.binary.unlink()
        self.assertEqual(self.run_check('--reserve', '0').splitlines()[-5:], out.splitlines()[-5:])

    def test_refuses_to_fill_the_disk(self):
        with self.assertRaisesRegex(SystemExit, 'GB are free'):
            self.run_check('--reserve', '1e9')
        self.assertFalse((self.root / 'out/code-f32').exists())


if __name__ == '__main__':
    unittest.main()

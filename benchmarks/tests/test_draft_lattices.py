from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import dflash
import draft_lattices

FIXTURE = Path(__file__).parent / 'fixtures' / 'dflash'


class Lattices(unittest.TestCase):
    """Expected values come from Splash's reference and MLX, see fixtures/dflash/generate.py."""

    def test_scores_after_every_candidate_equal_splash(self):
        expected = np.load(FIXTURE / 'expected.npz')
        tokens, starts = expected['tokens'].tolist(), expected['starts'].tolist()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            shutil.copy(FIXTURE / 'config.json', folder)
            shutil.copy(FIXTURE / 'draft.bin', folder / 'model.safetensors')
            draft = dflash.Draft(folder, rounded=False)
            table, head = expected['table'], expected['head']
            rows = dflash.guess_rows(draft, lambda ids: table[ids], tokens, expected['captures'], starts)
            # What dflash.py records: best first after the text's own tokens.
            ids, scores = dflash.run(draft, lambda ids: table[ids], lambda ids: head[ids], len(head), tokens,
                                     expected['captures'], starts)
            ids, found = draft_lattices.lattice(draft, rows, ids, scores, tokens, starts)
        candidates = expected['candidates']
        for block in range(len(starts)):
            place = [[np.flatnonzero(candidates[block, level] == token)[0] for token in ids[block, level]]
                     for level in range(7)]
            for level in range(7):
                before = place[level - 1] if level else [0]
                self.assertTrue((np.diff(expected['unary'][block, level][place[level]]) <= 2e-4).all())
                for row, last in enumerate(before):
                    wanted = expected['unary'][block, level] + expected['edges'][block, level, last]
                    np.testing.assert_allclose(found[block, level, row], wanted[place[level]], atol=2e-4)

    def test_codes_keep_the_distances(self):
        scores = np.array([[1.5, 3.25, -90.0, 3.0]], np.float32)
        np.testing.assert_array_equal(draft_lattices.encode(scores), [[1792, 0, 65535, 256]])


if __name__ == '__main__':
    unittest.main()

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import check_dflash


class CheckTest(unittest.TestCase):
    def lattice(self):
        ids = np.arange(16) + 100 * np.arange(7)[:, None]
        edges = np.zeros((7, 16, 16))
        edges[1, 3, 5] = 9  # Token 3 of the first level makes token 105 the best of the second
        return {'position': 2, 'anchor': 8, 'candidates': ids.ravel().tolist(),
                'unary': np.tile(-np.arange(16.0), 7).tolist(), 'edges': edges.ravel().tolist()}

    def test_follows_the_token_of_the_text(self):
        start, found = check_dflash.splash_guesses(self.lattice(), [6, 7, 8, 3, 999, 0, 0, 0, 0, 0])
        self.assertEqual(start, 3)
        # Token 999 is not a candidate, so the third level has no score to compare.
        self.assertEqual(sorted(found), [1, 2])
        ids, scores = found[2]
        self.assertEqual(ids[np.argmax(scores)], 105)

    def test_refuses_another_text(self):
        with self.assertRaises(ValueError):
            check_dflash.splash_guesses(self.lattice(), [6, 7, 9, 3])

    def test_overlap(self):
        one = np.array([1, 2]), np.log([0.75, 0.25])
        other = np.array([3, 1]), np.log([0.5, 0.5])
        self.assertEqual(check_dflash.compare(one, one), (1, True))
        overlap, same = check_dflash.compare(one, other)
        self.assertAlmostEqual(overlap, 0.5)
        self.assertFalse(same)

    def test_command(self):
        tokens = [6, 7, 8, 3, 999, 0, 0, 0, 0, 0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.array(tokens, dtype='<u4').tofile(root / 'text.u32')
            (root / 'sequences.txt').write_text(' '.join(map(str, tokens)))
            _, found = check_dflash.splash_guesses(self.lattice(), tokens)
            lines = []
            for level, (ids, scores) in found.items():
                order = np.argsort(-scores, kind='stable')
                pairs = '\t'.join(f'{ids[at]}:{scores[at]}' for at in order)
                lines.append(f'0\t3\t{level}\t{pairs}\n')
            (root / 'draft-top20.tsv').write_text(''.join(lines))
            (root / 'one.draft.json').write_text(json.dumps(self.lattice()))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                check_dflash.main([str(root), str(root / 'text.u32'), str(root / 'one.draft.json')])
        report = json.loads(output.getvalue())
        self.assertEqual((report['compared'], report['same_best']), (2, 1))
        self.assertAlmostEqual(report['least_overlap'], 1)


if __name__ == '__main__':
    unittest.main()

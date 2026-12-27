import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

import dflash
import wrong_guesses

FIXTURE = Path(__file__).parent / 'fixtures' / 'dflash'


class WrongGuesses(unittest.TestCase):
    def test_only_starts_whose_first_guess_is_wrong(self):
        tokens = [9, 1, 2, 3, 4]
        guesses = np.array([[2, 7], [8, 7], [5, 6]])
        found = wrong_guesses.branches(tokens, [2, 3, 4], guesses, 9)
        self.assertEqual(sorted(found), [[9, 1, 2, 3, 5, 6], [9, 1, 2, 8, 7]])

    def test_spread_covers_the_range_early(self):
        self.assertEqual(wrong_guesses.spread(list(range(10, 19)), 5), [10, 18, 14, 12, 16])
        self.assertEqual(sorted(wrong_guesses.spread([3, 5], 9)), [3, 5])
        self.assertEqual(wrong_guesses.spread([3], 2), [3])

    def test_command_alternates_between_the_texts(self):
        expected = np.load(FIXTURE / 'expected.npz')
        tokens, table, head = expected['tokens'], expected['table'], expected['head']
        target = lambda rows: table[rows], lambda rows: head[rows], len(head)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copy(FIXTURE / 'config.json', root)
            shutil.copy(FIXTURE / 'draft.bin', root / 'model.safetensors')
            texts = [{'name': name, 'kind': 'code', 'prompt': prompt} for name, prompt in (('one', 4), ('two', 6))]
            (root / 'texts.json').write_text(json.dumps(texts))
            for text in texts:
                (root / text['name']).mkdir()
                tokens.astype('<u4').tofile(root / f"{text['name']}.u32")
                expected['captures'].tofile(root / text['name'] / 'captures.f32')
            with mock.patch.object(dflash, 'open_target', return_value=target), \
                    contextlib.redirect_stdout(io.StringIO()):
                wrong_guesses.main(['model', str(root), str(root), str(root), str(root / 'out.txt'),
                                    '--each', '2', '--within', '8'])
            lines = [list(map(int, line.split())) for line in (root / 'out.txt').read_text().splitlines()]
        self.assertEqual(len(lines), 4)
        for line, first in zip(lines, (5, 7, 5, 7)):
            start = len(line) - 7
            self.assertTrue(first <= start < first + 8)
            self.assertEqual(line[:start], tokens[:start].tolist())
            self.assertNotEqual(line[start], tokens[start])


if __name__ == '__main__':
    unittest.main()

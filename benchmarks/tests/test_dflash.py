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
import drafts

FIXTURE = Path(__file__).parent / 'fixtures' / 'dflash'


class DFlash2(unittest.TestCase):
    """Expected values come from Splash's reference and MLX, see fixtures/dflash/generate.py."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        shutil.copy(FIXTURE / 'config.json', cls.folder)
        shutil.copy(FIXTURE / 'draft.bin', cls.folder / 'model.safetensors')
        cls.expected = np.load(FIXTURE / 'expected.npz')
        cls.tokens = cls.expected['tokens'].tolist()
        cls.starts = cls.expected['starts'].tolist()

    def draft(self, rounded=False, **changes):
        draft = dflash.Draft(self.folder, rounded)
        draft.config |= changes
        return draft

    def rows(self, draft, captures=None, tokens=None, starts=None):
        table = self.expected['table']
        return dflash.guess_rows(draft, lambda ids: table[ids], tokens or self.tokens,
                                 self.expected['captures'] if captures is None else captures, starts or self.starts)

    def test_rows_equal_splash(self):
        np.testing.assert_allclose(self.rows(self.draft()), self.expected['rows'], atol=1e-4)

    def test_guesses_equal_splash_after_the_same_token(self):
        head, compared = self.expected['head'], 0
        ids, scores = dflash.run(self.draft(), lambda rows: self.expected['table'][rows], lambda rows: head[rows],
                                 len(head), self.tokens, self.expected['captures'], self.starts)
        for block, start in enumerate(self.starts):
            for level in range(7):
                before = [0]  # The first guess follows the known token, Splash's only row of edges
                if level:
                    before = np.flatnonzero(self.expected['candidates'][block, level - 1]
                                            == self.tokens[start + level - 1])
                if not len(before):
                    continue
                wanted = self.expected['unary'][block, level] + self.expected['edges'][block, level, before[0]]
                order = np.argsort(-wanted)
                np.testing.assert_array_equal(ids[block, level], self.expected['candidates'][block, level][order])
                np.testing.assert_allclose(scores[block, level], wanted[order], atol=1e-4)
                compared += 1
        self.assertGreater(compared, 7)

    def test_a_chain_follows_its_own_guesses(self):
        head, expected = self.expected['head'], self.expected
        draft = self.draft()
        found = dflash.chain(draft, *dflash.candidates(
            draft, lambda rows: expected['table'][rows], lambda rows: head[rows], len(head), self.tokens,
            expected['captures'], self.starts), self.tokens, self.starts)
        for block in range(len(self.starts)):
            before = 0
            for level in range(7):
                ids = expected['candidates'][block, level]
                before = np.argmax(expected['unary'][block, level] + expected['edges'][block, level, before])
                self.assertEqual(found[block, level], ids[before])

    def test_weights_round_as_mlx_does(self):
        np.testing.assert_array_equal(dflash.round_weight(self.expected['weight']), self.expected['rounded'])

    def test_a_causal_row_reads_no_later_row(self):
        for causal in (True, False):
            draft = self.draft(is_causal=causal)
            attention = dflash.Attention(draft, 'layers.0.self_attn.', np.ones((8, 64), np.float32))
            x = np.random.default_rng(0).normal(size=(1, 8, 64)).astype(np.float32)
            positions = 8 + np.arange(8)[None]
            before = attention(x, positions)
            x[0, 7] += 1
            after = attention(x, positions)
            same = np.isclose(before, after, atol=1e-6).all(axis=-1)[0]
            self.assertEqual(same.tolist(), [causal] * 7 + [False])

    def test_a_row_reads_the_window_that_ends_at_it(self):
        draft = self.draft(sliding_window=6, is_causal=True)
        context = np.random.default_rng(0).normal(size=(12, 64)).astype(np.float32)
        x = np.random.default_rng(1).normal(size=(1, 8, 64)).astype(np.float32)
        positions = 12 + np.arange(8)[None]
        before = dflash.Attention(draft, 'layers.0.self_attn.', context)(x, positions)
        for changed, readers in ((6, 0), (7, 1), (9, 3), (11, 5)):
            other = context.copy()
            other[changed] += 1
            after = dflash.Attention(draft, 'layers.0.self_attn.', other)(x, positions)
            different = ~np.isclose(before, after, atol=1e-6).all(axis=-1)[0]
            self.assertEqual(different.tolist(), [True] * readers + [False] * (8 - readers))

    def test_guesses_stay_in_the_vocabulary_of_the_last_tokens(self):
        low, chinese, special, other = 5, 100_000, 248_045, 200_000
        self.assertEqual(dflash.vocabulary_limit([low] * 3 + [special], 4), 95_744)
        self.assertEqual(dflash.vocabulary_limit([chinese] + [low] * 63, 64), 148_288)
        self.assertEqual(dflash.vocabulary_limit([chinese] + [low] * 64, 65), 95_744)
        self.assertIsNone(dflash.vocabulary_limit([low, other], 2))
        self.assertEqual(dflash.vocabulary_limit([low, other], 1), 95_744)

    def test_best_tokens_across_parts_of_the_head(self):
        random = np.random.default_rng(4)
        head, rows = random.normal(size=(20_000, 8)).astype('f4'), random.normal(size=(2, 8)).astype('f4')
        head[17_000] = head[3]
        ids, scores = dflash.best_tokens(rows, lambda tokens: head[tokens], 20_000, 16, [None, 9_000])
        every = rows @ head.T
        np.testing.assert_allclose(scores[0], np.sort(every[0])[::-1][:16], rtol=1e-6)
        np.testing.assert_allclose(scores[1], np.sort(every[1, :9_000])[::-1][:16], rtol=1e-6)
        self.assertLess(ids[1].max(), 9_000)

    def test_command_writes_a_record_that_the_score_reads(self):
        root = self.folder / 'run'
        (root / 'captures' / 'one').mkdir(parents=True)
        np.array(self.tokens, dtype='<u4').tofile(root / 'one.u32')
        (root / 'texts.json').write_text(json.dumps([{'name': 'one', 'kind': 'code', 'prompt': 4}]))
        self.expected['captures'].tofile(root / 'captures' / 'one' / 'captures.f32')
        table, head = self.expected['table'], self.expected['head']
        target = lambda rows: table[rows], lambda rows: head[rows], len(head)
        with mock.patch.object(dflash, 'open_target', return_value=target), \
                contextlib.redirect_stdout(io.StringIO()):
            dflash.main(['model', str(self.folder), str(root), str(root / 'captures'), str(root / 'out'), '--stored'])
        rows = drafts.read_draft(root / 'out')[tuple(self.tokens)]
        # From one reply token on, up to the last start that the captures cover.
        self.assertEqual(sorted(rows), [(start, level) for start in range(5, 21) for level in range(1, 8)])
        ids, scores = dflash.run(self.draft(), *target, self.tokens, self.expected['captures'], [9])
        np.testing.assert_array_equal(rows[9, 3][0], ids[0, 2])
        np.testing.assert_allclose(rows[9, 3][1], scores[0, 2], atol=1e-4)

    def test_refuses_what_it_does_not_compute(self):
        config = json.loads((FIXTURE / 'config.json').read_text())
        for change in ({'final_logit_softcapping': 30.0}, {'target_hidden_reduction': 'stream_mean'}):
            with tempfile.TemporaryDirectory() as folder:
                changed = config | {'dflash_config': config['dflash_config'] | change}
                (Path(folder) / 'config.json').write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, next(iter(change))):
                    dflash.Draft(Path(folder))


if __name__ == '__main__':
    unittest.main()

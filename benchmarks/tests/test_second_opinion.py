import tempfile
import unittest
from pathlib import Path

import numpy as np

import test_guess_odds
from guess_odds import CANDIDATES, Text
from second_opinion import NO_EXPERT, concentration, judge, write


class SecondOpinion(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.record = self.folder / 'record'
        self.record.mkdir()
        self.names = [f'text-{seed}' for seed in range(3)]
        self.texts = [test_guess_odds.write(self.record, name, seed) for seed, name in enumerate(self.names)]

    def test_a_block_that_knows_the_target_gains_and_a_silent_one_does_not(self):
        knows = [np.log(text.target_odds[:, :CANDIDATES] + 1e-9) for text in self.texts]
        found = judge(self.texts, knows)
        self.assertGreater(min(found['gains']), 0.1)
        shares, gains = zip(*found['spread'])
        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertAlmostEqual(sum(gains), np.mean(found['gains']))
        # The target is the draft at half the temperature, so silence leaves only that gain.
        silent = judge(self.texts, [np.zeros((40, CANDIDATES)) for _ in self.texts])
        self.assertAlmostEqual(silent['weights'][0], 2.0, delta=0.05)

    def test_the_most_used_experts_come_from_the_other_texts(self):
        texts = [np.array([1, 1, 2, NO_EXPERT]), np.array([1, 3, 3, 3])]
        # Expert 1 is the only one that both use: 2 of 3 uses, and 1 of 4.
        np.testing.assert_allclose(concentration(texts)[0], (2 / 3 + 1 / 4) / 2)

    def test_a_written_record_holds_the_forms_scores(self):
        scores = [np.random.default_rng(seed).normal(size=(40, CANDIDATES)) for seed in range(3)]
        write(self.record, self.folder / 'form', self.names, self.texts, scores, [0.4, 0.9])
        again = Text(self.folder / 'form', 'text-1', 5, 'incoai')
        np.testing.assert_array_equal(again.block_ids[:, :CANDIDATES], self.texts[1].ids[:, 0])
        np.testing.assert_allclose(again.block_scores[:, :CANDIDATES], scores[1], atol=1e-6)
        np.testing.assert_array_equal(again.tokens, self.texts[1].tokens)


if __name__ == '__main__':
    unittest.main()

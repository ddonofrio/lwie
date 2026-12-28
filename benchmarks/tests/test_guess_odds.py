import tempfile
import unittest
from pathlib import Path

import numpy as np

from guess_odds import CANDIDATES, LEVELS, TOP, Text, features, fit, kept, report, softmax


def write(folder, name, seed, starts=40, first=5):
    """A reply whose target follows the draft's first level at half the temperature."""
    draw = np.random.default_rng(seed)
    ids = np.tile(np.arange(CANDIDATES), (starts, LEVELS, 1))
    scores = draw.integers(0, 4096, (starts, LEVELS, CANDIDATES, CANDIDATES))
    scores -= scores.min(axis=3, keepdims=True)
    # Every candidate before gives the same scores, so the target of a place has one answer.
    scores[:, 0] = scores[:, 0, :1]
    odds = np.zeros((starts, TOP))
    odds[:, :CANDIDATES] = softmax(-2.0 * scores[:, 0, 0] / 1024)
    files = {
        'tokens.u32': (draw.integers(0, CANDIDATES, first + starts), '<u4'),
        'target.ids.u32': (np.tile(np.arange(TOP), (starts, 1)), '<u4'), 'target.odds.f32': (odds, '<f4'),
        'incoai.ids.u32': (ids, '<u4'), 'incoai.scores.u16': (scores, '<u2'),
        'block.ids.u32': (np.tile(np.arange(TOP) + 4, (starts, 1)), '<u4'), 'block.scores.f32': (np.zeros((starts, TOP)), '<f4'),
    }
    for kind, (values, form) in files.items():
        values.astype(form).tofile(folder / f'{name}.{kind}')
    return Text(folder, name, first, 'incoai')


class GuessOdds(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.texts = [write(Path(self.folder.name), f'text-{seed}', seed) for seed in range(3)]

    def test_kept_is_what_two_odds_have_in_common(self):
        self.assertAlmostEqual(kept(np.array([[0.5, 0.3, 0.0]]), np.array([[0.2, 0.2, 0.6]])), 0.4)

    def test_a_fit_finds_the_temperature_of_the_target(self):
        found, target = features(self.texts[0], 0)
        weights = fit(found['draft'][..., None], target)
        self.assertAlmostEqual(weights[0], 2.0, delta=0.05)

    def test_a_gain_is_scored_on_the_text_left_out(self):
        found = report(self.texts, 0, ['temperature'])
        np.testing.assert_allclose(found['ceiling'], 1.0, atol=1e-6)
        for gain, today in zip(found['gains']['temperature'], found['kept']):
            self.assertGreater(gain + today, 0.98)
            self.assertLess(today, 0.9)

    def test_a_place_reads_no_token_after_its_start(self):
        text, level = self.texts[0], 2
        found, _ = features(text, level)
        starts = text.places(level)[0]
        row = len(starts) // 2
        end = text.first + starts[row]
        text.tokens[end + level:] = 0
        text.target_odds[starts[row]:] = 0
        again, _ = features(text, level)
        for name in found:
            np.testing.assert_array_equal(found[name][row], again[name][row], name)

    def test_a_candidate_that_the_block_does_not_list_is_marked(self):
        found, _ = features(self.texts[0], 0)
        np.testing.assert_array_equal(found['no block'][0], np.arange(CANDIDATES) < 4)
        self.assertNotIn('block', features(self.texts[0], 1)[0])


if __name__ == '__main__':
    unittest.main()

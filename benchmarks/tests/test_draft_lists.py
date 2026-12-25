import unittest

import numpy as np

import draft_lists
from draft_lists import SPECIAL, VOCABULARY, WIDER


class DraftListsTest(unittest.TestCase):
    def test_a_missed_token_is_listed_after_it_and_too_many_widen_the_range(self):
        # The prompt has one token, and every start follows one more.
        tokens = np.array([1, 50_000, 50_000, 60_000, 100_000, 3])
        best = np.full((5, 20), 7)
        best[1] = 70_000
        scored, missed = zip(*draft_lists.lists(tokens, 2, 5 - 1, best, 32_768, 1))
        self.assertEqual(missed, (False, False, True, True))
        self.assertTrue(all(run[50_000] and run[SPECIAL:].all() and run[:32_768].all() for run in scored))
        # The best tokens of a start count from the next one on.
        self.assertEqual([bool(run[70_000]) for run in scored], [False, False, True, True])
        self.assertEqual([bool(run[WIDER - 1]) for run in scored], [False, False, False, True])
        self.assertFalse(scored[3][WIDER])

    def test_splash_reads_the_range_of_the_last_64_tokens(self):
        self.assertEqual(draft_lists.splash_range(np.array([5, SPECIAL])), WIDER)
        self.assertEqual(draft_lists.splash_range(np.array([100_000])), 148_288)
        self.assertEqual(draft_lists.splash_range(np.array([200_000])), VOCABULARY)
        self.assertEqual(draft_lists.splash_range(np.array([200_000] + [5] * 64)), WIDER)

    def test_a_run_takes_the_time_that_was_measured(self):
        special = VOCABULARY - SPECIAL
        self.assertAlmostEqual(draft_lists.run_time(16_384 + special, True), 1.765)
        self.assertAlmostEqual(draft_lists.run_time(WIDER + special, False), 2.327)
        self.assertAlmostEqual(draft_lists.run_time(VOCABULARY, True), 3.444)
        timed = ((32_768, 1.0), (WIDER, 1.5), (VOCABULARY, 2.5))
        self.assertAlmostEqual(draft_lists.run_time(32_768 + special, True, timed), 1.0)
        self.assertAlmostEqual(draft_lists.run_time(VOCABULARY, False, timed), 2.5)


if __name__ == "__main__":
    unittest.main()

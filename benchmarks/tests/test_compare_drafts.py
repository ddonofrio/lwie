import unittest

import numpy as np

import compare_drafts

TEXT = (1, 2, 3)


def record(lines):
    return {TEXT: {key: (np.array(ids), np.log(np.array(odds))) for key, (ids, odds) in lines.items()}}


class CompareDrafts(unittest.TestCase):
    def test_a_record_shares_everything_with_itself(self):
        own = record({(2, 1): ([7, 8], [0.9, 0.1]), (2, 2): ([9, 5], [0.5, 0.5])})
        found = compare_drafts.compare(own, own)
        self.assertEqual((found['lines'], found['starts']), (2, 1))
        self.assertEqual((found['same_candidates'], found['starts_with_all_the_same'], found['same_first']), (1, 1, 1))
        self.assertAlmostEqual(found['shared_odds']['least'], 1)

    def test_differences_count_by_line_and_by_start(self):
        expected = record({(2, 1): ([7, 8], [0.9, 0.1]), (2, 2): ([9, 5], [0.6, 0.4]), (3, 1): ([4, 6], [0.7, 0.3])})
        # The same candidates in another order, another candidate, and an equal line.
        found = record({(2, 1): ([7, 8], [0.8, 0.2]), (2, 2): ([5, 3], [0.5, 0.5]), (3, 1): ([4, 6], [0.7, 0.3])})
        result = compare_drafts.compare(expected, found)
        self.assertAlmostEqual(result['same_candidates'], 2 / 3)
        self.assertAlmostEqual(result['starts_with_all_the_same'], 1 / 2)
        self.assertAlmostEqual(result['same_first'], 2 / 3)
        self.assertAlmostEqual(result['shared_odds']['mean'], (0.9 + 0.4 + 1) / 3)
        self.assertAlmostEqual(result['shared_odds']['least'], 0.4)
        # With a cut, only the first candidate of a line is left.
        self.assertAlmostEqual(compare_drafts.compare(expected, found, 0.0)['shared_odds']['mean'], 2 / 3)

    def test_a_missing_line_is_an_error(self):
        expected = record({(2, 1): ([7], [1.0]), (3, 1): ([7], [1.0])})
        with self.assertRaisesRegex(ValueError, '1 of 2 lines'):
            compare_drafts.compare(expected, record({(2, 1): ([7], [1.0])}))
        with self.assertRaisesRegex(ValueError, 'missing'):
            compare_drafts.compare({}, {})


if __name__ == '__main__':
    unittest.main()

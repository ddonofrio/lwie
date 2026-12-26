import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import row_experts
from row_experts import BLOCKS, EXPERTS, USED


def rows(*first):
    """Rows whose experts are eight in a row from the given ones, in every block."""
    used = np.zeros((len(first), BLOCKS, EXPERTS), bool)
    for row, start in enumerate(first):
        used[row, :, start:start + USED] = True
    return used


class RowExperts(unittest.TestCase):
    def test_new_experts_add_up_to_the_different_ones_of_the_pass(self):
        random = np.random.default_rng(3)
        used = np.zeros((8, BLOCKS, EXPERTS), bool)
        np.put_along_axis(used, random.permuted(np.tile(np.arange(EXPERTS), (8, BLOCKS, 1)), axis=2)[..., :USED], True, axis=2)
        total = USED + sum(row_experts.added(used[:row], used[row]) for row in range(1, 8))
        np.testing.assert_array_equal(total, used.any(axis=0).sum(axis=1))

    def test_a_child_that_shares_with_its_sibling_brings_less(self):
        # Three rows: the parent, its kept child and either the next one or the sibling.
        text, branch = rows(0, 10, 100), rows(0, 14)
        alone, beside = row_experts.places(text, branch, 1)[3]
        self.assertEqual((alone.mean(), beside.mean()), (8, 4))

    def test_reads_a_record_and_finds_where_a_branch_leaves_its_text(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'sequences.txt').write_text('5 6 7\n5 9\n')
            np.tile(np.arange(USED, dtype='<u2'), (5, BLOCKS, 1)).tofile(Path(folder) / 'experts.u16')
            texts = row_experts.read(folder)
        self.assertEqual([len(routes) for _, routes in texts], [3, 2])
        self.assertTrue(all((routes.sum(axis=2) == USED).all() for _, routes in texts))
        self.assertEqual(row_experts.fork(texts, np.array([5, 9, 1])), (1, 2))
        self.assertEqual(row_experts.fork(texts, np.array([5, 6, 8])), (0, 2))

    def test_the_timed_trees_keep_their_time(self):
        alone, beside = row_experts.prices({3: 0.5, 4: 1.0, 9: 2.0}, 0.2)
        self.assertEqual((alone[0], beside[0], alone[1]), (0, 0, 0))
        self.assertAlmostEqual(beside[1], -0.1)
        self.assertAlmostEqual(alone[2], 0.2)
        self.assertEqual(beside[2], 0)
        self.assertAlmostEqual(alone[14], 0.4)


if __name__ == '__main__':
    unittest.main()

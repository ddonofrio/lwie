import struct
import unittest

from embeddings import compare


class CompareVectors(unittest.TestCase):
    def test_scale_changes_the_difference_and_keeps_the_cosine(self):
        result = compare(struct.pack('<2f', 3, 4), struct.pack('<2f', 6, 8))
        self.assertAlmostEqual(result['cosine'], 1)
        self.assertEqual(result['max_abs'], 4)
        self.assertEqual(compare(struct.pack('<2f', 1, 0), struct.pack('<2f', 0, 1))['cosine'], 0)

    def test_rejects_vectors_without_a_comparison(self):
        one = struct.pack('<2f', 1, 0)
        for other in (b'', one[:4], struct.pack('<2f', 0, 0), struct.pack('<2f', float('nan'), 0)):
            with self.assertRaises(ValueError):
                compare(one, other)

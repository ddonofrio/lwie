import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import replay_record
import replay_report


class Records(unittest.TestCase):
    def test_a_record_keeps_the_odds_and_makes_every_token_possible(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            texts, target, lattices = folder / 'texts', folder / 'target', folder / 'draft'
            for path in (texts, target, lattices):
                path.mkdir()
            tokens = list(range(5, 17))
            np.array(tokens, '<u4').tofile(texts / 'one.u32')
            entry = {'name': 'one', 'kind': 'code', 'prompt': 2}
            (texts / 'texts.json').write_text(json.dumps([entry]))
            (target / 'sequences.txt').write_text(' '.join(map(str, tokens)) + '\n')
            # The token after four known ones is not among the target's.
            (target / 'top20.tsv').write_text(''.join(
                f'0\t{known}\t{99 if known == 4 else tokens[known]}:1.0\t50:0.5\t51:-9\n' for known in range(3, 12)))
            (lattices / 'lattices.json').write_text(json.dumps({'texts': [{'name': 'one', 'starts': [3, 2]}]}))
            np.zeros((2, 7, 16), '<u4').tofile(lattices / 'one.ids.u32')
            np.zeros((2, 7, 16, 16), '<u2').tofile(lattices / 'one.scores.u16')
            for rule in ('sampled', 'greedy'):
                out = folder / rule
                replay_record.main([str(texts), str(out), '--draft', f'incoai={lattices}',
                                    *(['--target', str(target)] if rule == 'sampled' else [])])
                index = json.loads((out / 'record.json').read_text())
                ids = np.fromfile(out / 'one.target.ids.u32', '<u4').reshape(-1, 20)
                share = np.fromfile(out / 'one.target.odds.f32', '<f4').reshape(-1, 20)
                self.assertEqual(ids[:, 0].tolist(), tokens[3:12])
                np.testing.assert_allclose(share.sum(axis=1), 1, atol=1e-6)
                self.assertEqual(share[1].tolist(), [1] + [0] * 19)
                self.assertEqual(index['texts'][0]['outside'], int(rule == 'sampled'))
                self.assertEqual(index['temperature'], int(rule == 'sampled'))
                self.assertEqual((out / 'one.incoai.scores.u16').stat().st_size, 2 * 7 * 256 * 2)
            sampled = np.fromfile(folder / 'sampled' / 'one.target.odds.f32', '<f4').reshape(-1, 20)
            np.testing.assert_allclose(sampled[0, :3], [1 / (1 + np.exp(-0.5)), 1 / (1 + np.exp(0.5)), 0], atol=1e-6)


class Reports(unittest.TestCase):
    def test_gains_compare_the_same_text(self):
        line = {'text': 'one', 'repeats': 1, 'rows': 40, 'drafts': 5, 'sizes': [0, 2, 8] + [0] * 14}
        slow = {**line, 'arm': {'name': 'slow'}, 'blocks': [[10, 40.0, 5], [10, 20.0, 5]]}
        fast = {**line, 'arm': {'name': 'fast'}, 'blocks': [[10, 20.0, 4], [10, 10.0, 4]]}
        rows = replay_report.summary([slow, fast])
        self.assertEqual(rows['fast']['all']['gain'], 1)
        self.assertEqual(rows['fast']['all']['interval'], [1, 1])
        self.assertEqual(rows['slow']['one']['tokens_per_cycle'], 2)
        self.assertEqual(rows['slow']['all']['ms_per_token'], 3)
        self.assertIn('+100.00%', replay_report.table(rows))


if __name__ == '__main__':
    unittest.main()

import contextlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import combined_drafts
import drafts

IDS = np.arange(4)


def row(random):
    share = random.dirichlet(np.ones(4))
    return IDS, share


class CombinedDrafts(unittest.TestCase):
    def test_two_drafts_follow_the_rule_over_every_draw(self):
        random = np.random.default_rng(3)
        for _ in range(20):
            target, first, second = row(random), row(random), row(random)
            p = target[1]
            emitted = np.zeros(4)
            rest = np.maximum(p - first[1], 0)
            rest /= rest.sum()
            for one, two in itertools.product(range(4), repeat=2):
                keep = min(1, p[one] / first[1][one])
                emitted[one] += first[1][one] * second[1][two] * keep
                emitted[two] += first[1][one] * second[1][two] * (1 - keep) * min(1, rest[two] / second[1][two])
            for token in range(4):
                self.assertAlmostEqual(combined_drafts.kept_by_two(target, first, second, token),
                                       emitted[token] / p[token])

    def test_one_draft_twice_is_never_worse_than_once(self):
        target, first = row(np.random.default_rng(1)), row(np.random.default_rng(2))
        for token in range(4):
            self.assertGreaterEqual(combined_drafts.kept_by_two(target, first, first, token) + 1e-12,
                                    drafts.kept_given_text(target, first, token, 1)[0])

    def test_rows(self):
        one, other = (np.array([4, 2]), np.array([0.75, 0.25])), (np.array([2, 9]), np.array([0.5, 0.5]))
        ids, share = combined_drafts.mean(one, other)
        self.assertEqual((ids.tolist(), share.tolist()), ([2, 4, 9], [0.375, 0.375, 0.25]))
        self.assertEqual(combined_drafts.equal(one, other), 0.125)
        self.assertEqual(combined_drafts.among(one, other)[0].tolist(), [2])
        self.assertIs(combined_drafts.among((np.array([7]), np.zeros(1)), other), other)

    def records(self, seed):
        random = np.random.default_rng(seed)
        tokens = random.integers(0, 6, 60).tolist()
        text = drafts.Text('one', 'code', tokens, 3)

        def guess():
            return np.arange(6), np.sort(random.normal(size=6))[::-1]

        target = {tuple(tokens): {(prefix,): guess() for prefix in range(1, 60)}}
        block, rest = ({tuple(tokens): {(start, level): (random.permutation(6), guess()[1])
                                        for start in range(1, 54) for level in range(1, 8)}} for _ in range(2))
        return text, target, block, rest

    def test_ends_agree_with_the_score_of_each_draft(self):
        text, target, block, rest = self.records(5)
        for rule in ('sampled', 'greedy'):
            found = combined_drafts.score([text], target, block, rest, rule)['ways']
            plain = drafts.score([text], target, {'block': block, 'rest': rest}, 7, rule,
                                 shapes={name: {'top_p': 0.9} for name in ('block', 'rest')})['drafts']
            self.assertAlmostEqual(found['whole']['first_kept'][0], plain['block']['levels'][0]['reached'])
            self.assertAlmostEqual(found['alone']['first_kept'][0], plain['rest']['levels'][0]['reached'])
            chain = {tuple(tree['children']): tree for tree in found['alone']['trees']}
            self.assertAlmostEqual(chain[1,]['tokens_per_pass'], plain['rest']['trees'][0]['tokens_per_pass'])
            self.assertTrue(all(tree['gain_over_alone'] == 0 for tree in found['alone']['trees']))

    def test_a_second_guess_costs_a_row_only_where_it_differs(self):
        text, target, block, rest = self.records(6)
        same = combined_drafts.score([text], target, rest, rest, 'greedy')['ways']['second']
        self.assertEqual({len(tree['children']) for tree in same['trees'] if tree['checked'] == int(tree['checked'])
                          and sum(tree['children']) == tree['checked']},
                         {len(tree['children']) for tree in same['trees']})
        other = combined_drafts.score([text], target, block, rest, 'greedy')['ways']['second']
        for tree in other['trees']:
            self.assertGreaterEqual(tree['checked'], sum(tree['children']))
            self.assertLessEqual(tree['checked'], sum(tree['children']) + 1)

    def test_command(self):
        text, target, block, rest = self.records(7)
        tokens = tuple(text.tokens)

        def pairs(guess):
            return '\t'.join(f'{token}:{value}' for token, value in zip(*guess))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('texts', 'target', 'block', 'rest'):
                (root / name).mkdir()
                (root / name / 'sequences.txt').write_text(' '.join(map(str, tokens)))
            np.array(tokens, dtype='<u4').tofile(root / 'texts' / 'one.u32')
            (root / 'texts' / 'texts.json').write_text(json.dumps([{'name': 'one', 'kind': 'code', 'prompt': 3}]))
            (root / 'target' / 'top20.tsv').write_text(''.join(
                f'0\t{prefix}\t{pairs(guess)}\n' for (prefix,), guess in target[tokens].items()))
            for name, record in (('block', block), ('rest', rest)):
                (root / name / 'draft-top20.tsv').write_text(''.join(
                    f'0\t{start}\t{level}\t{pairs(guess)}\n' for (start, level), guess in record[tokens].items()))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                combined_drafts.main([str(root / name) for name in ('texts', 'target', 'block', 'rest')])
        self.assertEqual(json.loads(output.getvalue()),
                         json.loads(json.dumps(combined_drafts.score([text], target, block, rest))))


if __name__ == '__main__':
    unittest.main()

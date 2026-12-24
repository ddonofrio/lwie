import contextlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import drafts
from drafts import Text, Tree


def emitted(target, guesses):
    """The published rule, one draw at a time: each token's chance to be a kept guess.

    `guesses` are the draws in order, with the draft's probabilities after each.
    """
    kept, reach, target = np.zeros(len(target)), 1.0, target.copy()
    for token, share in guesses:
        keep = min(1.0, target[token] / share[token])
        kept[token] += reach * keep
        reach *= 1 - keep
        if reach <= 1e-15:
            return kept, 0.0, target
        target = np.maximum(target - share, 0)
        target /= target.sum()
    return kept, reach, target


def draws(draft, children):
    """Every ordered draw without replacement, with its probability."""
    for order in itertools.permutations(np.flatnonzero(draft), min(children, np.count_nonzero(draft))):
        chance, share, guesses = 1.0, draft.copy(), []
        for token in order:
            guesses.append((token, share.copy()))
            chance *= share[token]
            share[token] = 0
            share = share / share.sum() if share.sum() else share
        yield chance, guesses


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.random = np.random.default_rng(1)

    def pair(self, size=5):
        target, draft = self.random.dirichlet(np.ones(size), 2)
        target[0] = 0
        draft[1] = 0
        return target / target.sum(), draft / draft.sum()

    def test_equals_the_rule_enumerated_over_every_draw(self):
        for children in (1, 2, 3):
            for _ in range(10):
                target, draft = self.pair()
                kept, total = np.zeros(5), np.zeros(5)
                for chance, guesses in draws(draft, children):
                    part, left, rest = emitted(target, guesses)
                    kept += chance * part
                    total += chance * (part + left * rest)
                np.testing.assert_allclose(total, target, atol=1e-12)
                np.testing.assert_allclose(drafts.accepted(target, draft, children), kept, atol=1e-12)

    def test_a_draft_equal_to_the_target_is_always_kept(self):
        target, _ = self.pair()
        for children in (1, 2, 3):
            np.testing.assert_allclose(drafts.accepted(target, target, children), target)

    def test_a_draft_with_fewer_tokens_than_children(self):
        target, draft = np.array([.5, .5, 0]), np.array([1., 0, 0])
        np.testing.assert_allclose(drafts.accepted(target, draft, 3), [.5, 0, 0])

    def test_the_share_of_an_emitted_token(self):
        target = np.array([4, 7, 9]), np.array([.5, .3, .2])
        draft = np.array([2, 7, 4]), np.array([.6, .3, .1])
        self.assertAlmostEqual(drafts.kept_given_text(target, draft, 4, 1)[0], .2)
        self.assertAlmostEqual(drafts.kept_given_text(target, draft, 7, 1)[0], 1)
        self.assertEqual(drafts.kept_given_text(target, draft, 9, 2), [0, 0])
        # The target never emits these two.
        self.assertEqual(drafts.kept_given_text(target, draft, 2, 1), [0])
        self.assertEqual(drafts.kept_given_text(target, draft, 50, 1), [0])


class Odds(unittest.TestCase):
    def test_keeps_the_fewest_tokens_that_pass_top_p(self):
        scores = np.log([[.5, .3, .15, .05]])
        np.testing.assert_allclose(drafts.odds(scores, 20, .7)[0], [.625, .375, 0, 0])
        np.testing.assert_allclose(drafts.odds(scores, 20, .9)[0], [.5 / .95, .3 / .95, .15 / .95, 0])
        np.testing.assert_allclose(drafts.odds(scores, 2, .99)[0], [.625, .375, 0, 0])
        np.testing.assert_allclose(drafts.odds(scores, 20, 0)[0], [1, 0, 0, 0])

    def test_temperature_comes_first(self):
        np.testing.assert_allclose(drafts.odds(np.log([[.8, .2]]), 20, 1, .5)[0], [.64 / .68, .04 / .68])


class Passes(unittest.TestCase):
    """Reading passes off a sampled text equals running the decoder, on average."""

    def model(self, seed, size=3, depth=3):
        """A target that depends on the last token, and a draft that also depends on the level."""
        random = np.random.default_rng(seed)
        return random.dirichlet(np.ones(size), size), random.dirichlet(np.ones(size), (depth, size))

    def decode(self, target, draft, tree, positions):
        """Expected passes that begin at each position, from the decoder itself."""
        size, shape = len(target), tree.children
        begins = np.zeros((positions + len(shape) + 2, size))
        begins[0, 0] = 1
        for position in range(positions):
            # The chance that this pass has kept a path that ends in each token.
            path = begins[position].copy()
            for level, children in enumerate(shape):
                onward = np.zeros(size)
                for token in range(size):
                    for chance, guesses in draws(draft[level, token], children):
                        kept, left, rest = emitted(target[token], guesses)
                        first = kept if not tree.leaves else np.where(np.arange(size) == guesses[0][0], kept, 0)
                        onward += path[token] * chance * first
                        # A kept leaf ends the path and the target emits one more token.
                        begins[position + level + 2] += path[token] * chance * (kept - first) @ target
                        begins[position + level + 1] += path[token] * chance * left * rest
                path = onward
            begins[position + len(shape) + 1] += path @ target
        return begins[:positions].sum(axis=1)

    def test_expected_passes_equal_the_decoder(self):
        positions = 4
        for seed, tree in enumerate([Tree((1,)), Tree((1, 1, 1)), Tree((2, 1)), Tree((3, 2)), Tree((2, 2, 1)),
                                     Tree((2, 1), True), Tree((3, 2, 2), True)]):
            shape = tree.children
            target, draft = self.model(seed)
            length = positions + len(shape)
            ids = np.arange(3)
            shares = np.array([[[drafts.kept_given_text((ids, target[last]), (ids, draft[level, last]), token, 3)
                                 for token in ids] for last in ids] for level in range(len(shape))])
            found = np.zeros(positions)
            for text in itertools.product(range(3), repeat=length):
                tokens = (0, *text)
                chance = np.prod([target[a, b] for a, b in itertools.pairwise(tokens)])
                kept = np.array([[shares[level, tokens[start + level], tokens[start + level + 1]]
                                  for level in range(len(shape))] for start in range(positions)])
                found += chance * drafts.visits(drafts.lengths(kept, tree))
            np.testing.assert_allclose(found, self.decode(target, draft, tree, positions), atol=1e-12)

    def test_passes_begin_after_the_kept_guesses_and_one_more(self):
        # Two guesses kept at every start: three tokens a pass.
        stops = drafts.lengths(np.ones((7, 2, 1)), Tree((1, 1)))
        np.testing.assert_allclose(stops, [[0, 0, 1]] * 7)
        np.testing.assert_allclose(drafts.visits(stops), [1, 0, 0, 1, 0, 0, 1])

    def test_an_average_over_starts_would_be_wrong(self):
        # Four right guesses and a wrong one: every pass begins right after the wrong one.
        kept = np.tile([1., 1, 1, 1, 0], 40)
        length = np.array([[kept[start:start + 4]] for start in range(196)]).transpose(0, 2, 1)
        stops = drafts.lengths(length, Tree((1,) * 4))
        begins = drafts.visits(stops)
        yields = 1 + stops @ np.arange(5)
        self.assertAlmostEqual((begins * yields).sum() / begins.sum(), 5)
        self.assertAlmostEqual(yields.mean(), 3, delta=.05)

    def test_switching_takes_the_better_draft_at_each_start(self):
        easy = np.tile([1., 0], 20)[:, None, None]
        first, second = (drafts.lengths(kept, Tree((1,))) for kept in (easy, 1 - easy))
        self.assertAlmostEqual(drafts.fewest_passes([first]), drafts.visits(first).sum())
        self.assertAlmostEqual(drafts.fewest_passes([second]), drafts.visits(second).sum())
        self.assertEqual(drafts.fewest_passes([first, second]), 20)

    def test_trees(self):
        self.assertEqual(set(drafts.trees(2, 5, 2)), {
            Tree((1,)), Tree((1, 1)), Tree((2,)), Tree((2, 1)), Tree((2, 1), True), Tree((2, 2), True)})
        rows = [(tree.checked, tree.drafted) for tree in (
            Tree((1, 1)), Tree((2, 1)), Tree((2, 1), True), Tree((3, 2, 1)), Tree((3, 2, 1), True))]
        self.assertEqual(rows, [(3, 2), (5, 3), (4, 2), (16, 10), (7, 3)])


class Records(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.random = np.random.default_rng(3)

    def write(self, name, tokens, lines, file='draft-top20.tsv'):
        folder = self.root / name
        folder.mkdir()
        (folder / 'sequences.txt').write_text(' '.join(map(str, tokens)) + '\n')
        (folder / file).write_text(''.join(lines))
        return folder

    def line(self, *keys, tokens, best):
        others = [token for token in range(30, 40) if token != best]
        pairs = [f'{best}:9.5', *(f'{token}:{-index}' for index, token in enumerate(others))]
        return '\t'.join(map(str, (0, *keys))) + '\t' + '\t'.join(pairs) + '\n'

    def record(self, wrong=()):
        """A greedy text, its target and a draft that fails at the `wrong` tokens."""
        tokens = [1, 2, 3, *self.random.integers(10, 20, 37).tolist()]
        target = self.write('target', tokens, [self.line(prefix, tokens=tokens, best=tokens[prefix])
                                               for prefix in range(3, 40)], 'top20.tsv')
        lines = [self.line(start, level, tokens=tokens,
                           best=5 if start + level - 1 in wrong else tokens[start + level - 1])
                 for start in range(4, 40) for level in (1, 2) if start + level <= 40]
        return Text('one', 'code', tokens, 3), drafts.read_target(target), lines

    def test_greedy_report(self):
        text, target, lines = self.record(wrong={10})
        draft = drafts.read_draft(self.write('draft', text.tokens, lines))
        report = drafts.score([text], target, {'own': draft}, 2, 'greedy')
        self.assertEqual(report['outside_target'], 0)
        self.assertEqual(report['starts'], 35)
        own = report['drafts']['own']
        # Starts 4, 7, 10 (a wrong guess, one token), 11, 14, .. 38.
        self.assertAlmostEqual(own['chain']['tokens_per_pass'], (12 * 3 + 1) / 13)
        self.assertAlmostEqual(own['levels'][0]['reached'], 34 / 35)
        self.assertEqual(own['groups'].keys(), {'code, reasoning'})

    def test_the_answer_starts_after_the_reasoning_closes(self):
        text, target, lines = self.record()
        close = text.tokens[20]
        draft = drafts.read_draft(self.write('draft', text.tokens, lines))
        report = drafts.score([text], target, {'own': draft}, 2, 'greedy', think_end=close)
        self.assertEqual(report['drafts']['own']['groups'].keys(), {'code, reasoning', 'code, answer'})

    def test_sampled_rule_with_a_sure_target_equals_the_greedy_one(self):
        text, target, lines = self.record(wrong={10, 25})
        draft = drafts.read_draft(self.write('draft', text.tokens, lines))
        rates = [drafts.score([text], target, {'own': draft}, 2, rule)['drafts']['own']['chain']['tokens_per_pass']
                 for rule in ('sampled', 'greedy')]
        self.assertAlmostEqual(rates[0], rates[1], places=2)

    def test_compares_two_drafts_on_the_same_starts(self):
        text, target, lines = self.record(wrong={10})
        good = drafts.read_draft(self.write('good', text.tokens, lines))
        # The other draft stops earlier and never keeps a guess.
        bad = drafts.read_draft(self.write('bad', text.tokens, [
            self.line(start, level, tokens=text.tokens, best=5) for start in range(4, 30) for level in (1, 2)]))
        report = drafts.score([text], target, {'bad': bad, 'good': good}, 2, 'greedy')
        self.assertEqual(report['starts'], 26)
        self.assertEqual(report['drafts']['bad']['chain']['tokens_per_pass'], 1)
        side = report['comparison']['chain']
        self.assertGreater(side['gain_of_second'], 1)
        self.assertAlmostEqual(side['most_gain_of_switching'], 0)

    def test_each_draft_has_its_own_cuts(self):
        self.assertEqual(drafts.by_draft(['1', 'own=0.5'], ['block', 'own'], 0.95), {'block': 1, 'own': 0.5})
        self.assertEqual(drafts.by_draft(['own=1'], ['block', 'own'], 0.95), {'block': 0.95, 'own': 1})
        with self.assertRaises(ValueError):
            drafts.by_draft(['other=1'], ['block', 'own'], 0.95)
        text = drafts.Text('one', 'code', [5, 0, 1, 1, 1], 1)
        tokens, ids = tuple(text.tokens), np.array([0, 1])
        target = {tokens: {(prefix,): (ids, np.zeros(2)) for prefix in range(1, 5)}}
        draft = {tokens: {(start, 1): (ids, np.array([0, np.log(0.25)])) for start in range(2, 5)}}
        found = drafts.score([text], target, {'cut': draft, 'whole': draft}, 1,
                             shapes={'cut': {'top_p': 0.5}, 'whole': {'top_p': 1}})['drafts']
        self.assertEqual([found[name]['odds']['top_p'] for name in ('cut', 'whole')], [0.5, 1])
        # Token 1 is never a guess of the cut draft. The whole one offers it at 0.2 of the target's 0.5.
        self.assertAlmostEqual(found['cut']['levels'][0]['reached'], 0)
        self.assertAlmostEqual(found['whole']['levels'][0]['reached'], 0.4)

    def test_counts_tokens_the_target_would_not_emit(self):
        text, target, lines = self.record()
        draft = drafts.read_draft(self.write('draft', text.tokens, lines))
        ids, scores = target[tuple(text.tokens)][12,]
        target[tuple(text.tokens)][12,] = np.where(ids == ids[0], 5, ids), scores
        for rule in ('sampled', 'greedy'):
            report = drafts.score([text], target, {'own': draft}, 2, rule)
            self.assertAlmostEqual(report['outside_target'], 1 / 36)

    def test_refuses_gaps_and_unordered_scores(self):
        text, target, lines = self.record()
        gap = [line for line in lines if not line.startswith('0\t9\t1\t')]
        with self.assertRaisesRegex(ValueError, 'start 9'):
            drafts.score([text], target, {'own': drafts.read_draft(self.write('gap', text.tokens, gap))}, 2)
        with self.assertRaisesRegex(ValueError, 'no record from own'):
            drafts.score([text], target, {'own': {}}, 2)
        with self.assertRaisesRegex(ValueError, ':2:'):
            drafts.read_draft(self.write('twice', text.tokens, [lines[0], lines[0]]))
        with self.assertRaisesRegex(ValueError, 'best first'):
            drafts.read_draft(self.write('order', text.tokens, ['0\t4\t1\t7:1\t8:2\n']))

    def test_logits_give_the_same_rows_as_the_best_tokens(self):
        logits = self.random.normal(size=(2, 50)).astype('<f4')
        logits[1, [7, 9]] = 5  # Equal scores: the lower ID first
        folder = self.write('logits', [1, 2, 3], ['0 1\n', '0 2\n'], 'records.txt')
        logits.tofile(folder / 'logits.f32')
        rows = drafts.read_target(folder)[1, 2, 3]
        self.assertEqual(rows[2,][0][:2].tolist(), [7, 9])
        order = np.lexsort((np.arange(50), -logits[0]))[:20]
        np.testing.assert_array_equal(rows[1,][0], order)
        np.testing.assert_array_equal(rows[1,][1], logits[0][order])
        drafts.main(['best', str(folder)])
        (folder / 'logits.f32').unlink()
        kept = drafts.read_target(folder)[1, 2, 3]
        for key, row in rows.items():
            np.testing.assert_array_equal(kept[key], row)

    def test_command_reads_one_folder_per_text(self):
        text, _, lines = self.record(wrong={10})
        self.write('draft', text.tokens, lines)
        texts = self.root / 'texts'
        texts.mkdir()
        np.array(text.tokens, dtype='<u4').tofile(texts / 'one.u32')
        index = json.dumps([{'name': 'one', 'kind': 'code', 'prompt': 3}])
        (texts / 'texts.json').write_text(index)
        joined = self.root / 'joined'
        joined.mkdir()
        (joined / 'texts.json').write_text(index)
        (self.root / 'target').rename(joined / 'one')
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            drafts.main(['score', str(texts), str(joined), f"own={self.root / 'draft'}", '--depth', '2', '--rule', 'greedy'])
        self.assertAlmostEqual(json.loads(printed.getvalue())['drafts']['own']['chain']['tokens_per_pass'], 37 / 13)


if __name__ == '__main__':
    unittest.main()

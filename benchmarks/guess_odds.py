"""Fit odds for the draft's 16 candidates and count how much of the target's odds one guess keeps.

Reads a folder of replay_record.py. Weights are fitted on all texts but one and
scored on that one. See qwen4-replay.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

LEVELS, CANDIDATES, TOP = 7, 16, 20
# Scores further from the best one count as this far.
FAR = -15.0
# What each source adds to the draft's score.
SOURCES = {
    'temperature': [],
    'shape': ['sureness', 'entropy', 'first', 'alone'],
    'text': ['near', 'whole', 'pairs', 'triples'],
    'target before': ['target 1', 'target 2'],
    'runs before': ['run 1', 'no run 1', 'run 2', 'no run 2', 'run 3', 'no run 3'],
    'block': ['block', 'no block'],
}


def softmax(scores):
    odds = np.exp(scores - scores.max(axis=1, keepdims=True))
    return odds / odds.sum(axis=1, keepdims=True)


def from_best(scores):
    return np.maximum(scores - scores.max(axis=1, keepdims=True), FAR)


def spread(ids, odds, candidates):
    """The odds of each candidate, from rows that list some tokens and theirs."""
    return ((ids[:, None, :] == candidates[:, :, None]) * odds[:, None, :]).sum(axis=2)


class Text:
    """One recorded reply."""

    def __init__(self, folder, name, first, draft):
        def read(kind, form, *shape):
            return np.fromfile(folder / f'{name}.{kind}', form).reshape(-1, *shape)

        self.name, self.first = name, first
        self.tokens = read('tokens.u32', '<u4').astype(int)
        self.target_ids = read('target.ids.u32', '<u4', TOP).astype(int)
        self.target_odds = read('target.odds.f32', '<f4', TOP).astype(float)
        self.ids = read(f'{draft}.ids.u32', '<u4', LEVELS, CANDIDATES).astype(int)
        self.scores = read(f'{draft}.scores.u16', '<u2', LEVELS, CANDIDATES, CANDIDATES) / -1024
        self.block_ids = read('block.ids.u32', '<u4', TOP).astype(int)
        self.block_scores = read('block.scores.f32', '<f4', TOP).astype(float)

    def scores_after(self, starts, level):
        """The scores of a level after the reply's own token, and whether that token was a candidate."""
        if level == 0:
            return self.scores[starts, 0, 0], np.ones(len(starts), bool)
        before = self.ids[starts, level - 1] == self.tokens[self.first + starts + level - 1][:, None]
        return self.scores[starts, level, before.argmax(axis=1)], before.any(axis=1)

    def places(self, level):
        """(starts, candidates, scores, the target's odds of the candidates) where the token before is a candidate."""
        starts = np.arange(min(len(self.ids), len(self.target_ids) - level))
        scores, known = self.scores_after(starts, level)
        starts, scores = starts[known], scores[known]
        ids = self.ids[starts, level]
        return starts, ids, scores, spread(self.target_ids[starts + level], self.target_odds[starts + level], ids)


def features(text, level):
    """The inputs of a fit for each candidate, by name, and the target's odds. The draft's score is `draft`."""
    starts, ids, scores, target = text.places(level)
    odds, score = softmax(scores), from_best(scores)
    found = {
        'draft': score,
        'sureness': score * odds.max(axis=1, keepdims=True),
        'entropy': score * -(odds * np.log(odds + 1e-12)).sum(axis=1, keepdims=True),
        'first': (np.arange(CANDIDATES) == scores.argmax(axis=1)[:, None]) * 1.0,
        'alone': from_best(text.scores[starts, level].mean(axis=1)),
    }
    counts = {name: np.zeros(ids.shape) for name in SOURCES['text']}
    for row, (start, candidates) in enumerate(zip(starts, ids)):
        # The loop knows the tokens up to the start. Those of this branch are guesses.
        end = text.first + start
        known, before = text.tokens[:end], text.tokens[end + level - 2:end + level]
        pairs = np.flatnonzero(known[:-1] == before[1])
        triples = pairs[(pairs > 0) & (known[pairs - 1] == before[0])]
        for name, seen in [('near', known[-64:]), ('whole', known), ('pairs', known[pairs + 1]), ('triples', known[triples + 1])]:
            counts[name][row] = np.log1p((seen[:, None] == candidates).sum(axis=0))
    found.update(counts)
    for back in (1, 2):
        at = np.maximum(starts - back, 0)
        seen = spread(text.target_ids[at], text.target_odds[at], ids) * (starts >= back)[:, None]
        found[f'target {back}'] = np.log1p(TOP * seen)
    for back in (1, 2, 3):
        run, missing = np.zeros(ids.shape), np.zeros(ids.shape)
        if level + back < LEVELS:
            at = np.maximum(starts - back, 0)
            older, known = text.scores_after(at, level + back)
            usable = (known & (starts >= back))[:, None]
            there = (text.ids[at, level + back][:, None, :] == ids[:, :, None]).any(axis=2)
            run = spread(text.ids[at, level + back], from_best(older), ids) * usable
            missing = (usable & ~there) * 1.0
        found[f'run {back}'], found[f'no run {back}'] = run, missing
    if level == 0:
        listed = (text.block_ids[starts][:, None, :] == ids[:, :, None]).any(axis=2)
        found['block'] = spread(text.block_ids[starts], from_best(text.block_scores[starts]), ids)
        found['no block'] = ~listed * 1.0
    return found, target


def kept(target, odds):
    """The share of guesses kept: what the two odds have in common."""
    return np.minimum(target, odds).sum(axis=1).mean()


def stack(found, names):
    return np.stack([found[name] for name in names], axis=-1)


def fit(inputs, target, steps=1500, rate=0.02):
    """Weights whose odds have most in common with the target's, by Adam from the draft's own odds.

    `inputs` is rows × candidates × names, the draft's score first.
    """
    scale = inputs.std(axis=(0, 1)) + 1e-9
    inputs, start = inputs / scale, np.eye(inputs.shape[2])[0] * scale[0]
    weights, mean, square = start.copy(), 0.0, 0.0
    for step in range(1, steps + 1):
        odds = softmax(inputs @ weights)
        below = (odds < target) * 1.0
        pull = (below - (below * odds).sum(axis=1, keepdims=True)) * odds
        slope = np.einsum('rc,rcn->n', pull, inputs) / len(inputs) - 1e-4 * (weights - start)
        mean, square = 0.9 * mean + 0.1 * slope, 0.999 * square + 0.001 * slope ** 2
        weights = weights + rate * (1 - step / steps) * (mean / (1 - 0.9 ** step)) / (np.sqrt(square / (1 - 0.999 ** step)) + 1e-9)
    return weights / scale


def report(texts, level, sources):
    """The ceiling and today's share of a level, and what each source gains on the text left out."""
    data = [features(text, level) for text in texts]
    base = np.array([kept(target, softmax(found['draft'])) for found, target in data])
    gains = {}
    for source in sources:
        names = ['draft', *SOURCES[source]]
        if any(name not in data[0][0] for name in names):
            continue
        scores = []
        for out, (found, target) in enumerate(data):
            rest = [pair for index, pair in enumerate(data) if index != out]
            weights = fit(np.concatenate([stack(pair[0], names) for pair in rest]), np.concatenate([pair[1] for pair in rest]))
            scores.append(kept(target, softmax(stack(found, names) @ weights)))
        gains[source] = (np.array(scores) - base).tolist()
    return {'level': level + 1, 'ceiling': [target.sum(axis=1).mean() for _, target in data], 'kept': base.tolist(), 'gains': gains}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('record', type=Path, help='folder of replay_record.py')
    parser.add_argument('--draft', default='incoai')
    parser.add_argument('--levels', type=int, default=LEVELS)
    parser.add_argument('--sources', nargs='*', default=['temperature'], choices=list(SOURCES))
    args = parser.parse_args()
    record = json.loads((args.record / 'record.json').read_text())
    texts = [Text(args.record, text['name'], text['first'], args.draft) for text in record['texts']]
    for level in range(args.levels):
        found = report(texts, level, args.sources)
        print(f"level {found['level']}: {np.mean(found['ceiling']):.1%} on the candidates, {np.mean(found['kept']):.1%} kept")
        for source, gains in found['gains'].items():
            print(f'  {source:14} {100 * np.mean(gains):+.2f} points, by text', ' '.join(f'{100 * gain:+.2f}' for gain in gains), flush=True)


if __name__ == '__main__':
    main()

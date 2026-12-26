"""Compare the guesses of dflash.py with those of Splash on the same text.

Splash's teacher-logits writes the candidates of one start per window with
--draft yes. Every position is compared after the token the text holds before
it, where Splash has that token among its candidates.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import drafts

LEVELS, CANDIDATES = 7, 16


def splash_guesses(lattice, tokens):
    """{level: (IDs, scores)} of a lattice, for the levels whose text token before is a candidate."""
    start = lattice['position'] + 1
    if tokens[start - 1] != lattice['anchor']:
        raise ValueError(f'the text does not hold token {lattice["anchor"]} before start {start}')
    ids = np.array(lattice['candidates']).reshape(LEVELS, CANDIDATES)
    unary = np.array(lattice['unary']).reshape(LEVELS, CANDIDATES)
    edges = np.array(lattice['edges']).reshape(LEVELS, CANDIDATES, CANDIDATES)
    found = {1: (ids[0], unary[0] + edges[0, 0])}
    for level in range(2, LEVELS + 1):
        before = np.flatnonzero(ids[level - 2] == tokens[start + level - 2])
        if len(before):
            found[level] = ids[level - 1], unary[level - 1] + edges[level - 1, before[0]]
    return start, found


def compare(guess, other):
    """How much of the odds both share, and whether the first choice is equal."""
    sides = []
    for ids, scores in (guess, other):
        order = np.argsort(-scores, kind='stable')
        share = drafts.odds(scores[order][None], top_p=1)[0]
        sides.append(dict(zip(ids[order].tolist(), share.tolist())))
    overlap = sum(min(share, sides[1].get(token, 0)) for token, share in sides[0].items())
    return overlap, next(iter(sides[0])) == next(iter(sides[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('draft', type=Path, help='folder that dflash.py wrote')
    parser.add_argument('tokens', type=Path, help='the .u32 file of the text')
    parser.add_argument('lattices', type=Path, nargs='+', help='.draft.json files of teacher-logits')
    args = parser.parse_args(argv)
    tokens = tuple(np.fromfile(args.tokens, dtype='<u4').tolist())
    record = drafts.read_draft(args.draft)[tokens]
    report = []
    for path in args.lattices:
        start, found = splash_guesses(json.loads(path.read_text()), tokens)
        for level, guess in found.items():
            overlap, same = compare(record[start, level], guess)
            report.append({'start': start, 'level': level, 'overlap': overlap, 'same_best': same})
    overlaps = [row['overlap'] for row in report]
    print(json.dumps({'compared': len(report), 'mean_overlap': float(np.mean(overlaps)), 'least_overlap': min(overlaps),
                      'same_best': float(np.mean([row['same_best'] for row in report])), 'rows': report}, indent=2))


if __name__ == '__main__':
    main()

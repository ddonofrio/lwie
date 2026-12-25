"""Score one draft's first guess together with another draft's later guesses.

DFlash2 scores its later guesses after whatever token comes before them, so
another draft can choose the first one. This tool reads the records that
drafts.py scores and counts what each way of joining the two would keep.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import drafts
from drafts import Tree

CHAIN = 7


def among(guess, other):
    """`guess` limited to the tokens that `other` names, or `other` where they share none."""
    found = np.isin(guess[0], other[0])
    return (guess[0][found], guess[1][found]) if found.any() else other


def mean(one, other):
    """The average of two (IDs, probabilities) rows."""
    ids = np.union1d(one[0], other[0])
    share = np.zeros(len(ids))
    for tokens, values in (one, other):
        share[np.searchsorted(ids, tokens)] += values / 2
    return ids, share


def kept_by_two(target, first, second, token):
    """Like drafts.kept_given_text for two guesses drawn from two drafts, `first` tested first."""
    ids = np.union1d(np.union1d(target[0], first[0]), second[0])
    p, q, r = (np.zeros(len(ids)) for _ in range(3))
    for row, (tokens, values) in ((p, target), (q, first), (r, second)):
        row[np.searchsorted(ids, tokens)] = values
    place = np.searchsorted(ids, token)
    if place == len(ids) or ids[place] != token or p[place] == 0:
        return 0.0
    kept = np.minimum(p, q)
    rest = p - kept
    refused = rest.sum()
    # A second guess equal to a refused first one has nothing left in `rest`.
    later = refused * min(rest[place] / refused, r[place]) if refused > 0 else 0
    return min(1.0, (kept[place] + later) / p[place])


def equal(first, second):
    """The probability that both drafts draw the same token."""
    shared, places, others = np.intersect1d(first[0], second[0], return_indices=True)
    return float(first[1][places] @ second[1][others]) if len(shared) else 0.0


def cut(guess, top_p):
    order = np.argsort(-guess[1], kind='stable')
    return guess[0][order], drafts.odds(guess[1][order][None], top_p=top_p)[0]


def first_level(target, block, rest, token, children, rule, block_cut, rest_cut):
    """{way: kept by number of children} for the first guess, and how often the two drafts differ."""
    limited = among(block, rest)
    if rule == 'greedy':
        # At temperature 0 every draft offers its best tokens in order.
        both = mean(cut(limited, 1), cut(rest, 1))
        order = both[0][np.argsort(-both[1], kind='stable')]
        ways = {'alone': rest[0], 'whole': block[0], 'among': limited[0], 'mean': order}
        found = {way: [float(token in ids[:count]) for count in range(1, children + 1)] for way, ids in ways.items()}
        target = np.array([token]), np.ones(1)
        own, whole, near = ((ids[:1], np.ones(1)) for ids in (rest[0], block[0], limited[0]))
    else:
        own, whole, near = cut(rest, rest_cut), cut(block, block_cut), cut(limited, block_cut)
        ways = {'alone': own, 'whole': whole, 'among': near, 'mean': mean(near, own)}
        found = {way: drafts.kept_given_text(target, guess, token, children) for way, guess in ways.items()}
    pairs = {'second': (own, whole), 'second_among': (own, near), 'after_among': (near, own)}
    for way, (one, other) in pairs.items():
        base = found['among' if way == 'after_among' else 'alone'][0]
        found[way] = [base, kept_by_two(target, one, other, token)] + [0.0] * (children - 2)
    return found, {way: 1 - equal(*pair) for way, pair in pairs.items()}


def score(texts, target, block, rest, rule='sampled', children=4, rows=16, block_cut=0.9, rest_cut=0.9):
    kept, differ = {}, {}
    for text in texts:
        tokens = tuple(text.tokens)
        starts = drafts.align(text, target, {'block': block, 'rest': rest}, CHAIN)
        base, _ = drafts.measure(text, starts, target, rest, CHAIN, rule, children,
                                 {'top_k': drafts.TOP_K, 'top_p': rest_cut, 'temperature': 1.0})
        parts = []
        for start in starts:
            ids, scores = target[tokens][start,]
            parts.append(first_level((ids, drafts.odds(scores[None])[0]), block[tokens][start, 1],
                                     rest[tokens][start, 1], tokens[start], children, rule, block_cut, rest_cut))
        for way in parts[0][0]:
            values = base.copy()
            values[:, 0] = [found[way] for found, _ in parts]
            kept.setdefault(way, []).append(values)
        for way in parts[0][1]:
            differ.setdefault(way, []).append(np.array([part[way] for _, part in parts]))

    def walk(way, tree):
        found = []
        for index, values in enumerate(kept[way]):
            stops = drafts.lengths(values, tree)
            begins = drafts.visits(stops)
            extra = differ[way][index] if way in differ and tree.children[0] == 2 else np.zeros(len(begins))
            found.append(np.stack([begins * (1 + stops @ np.arange(stops.shape[1])), begins, begins * extra], axis=1))
        return found

    def blocks(way, tree):
        return np.concatenate([[part.sum(axis=0)[:2] for part in
                                np.array_split(walked, max(1, len(walked) // drafts.BLOCK))]
                               for walked in walk(way, tree)])

    report = {'rule': rule, 'block_cut': block_cut, 'rest_cut': rest_cut, 'ways': {}}
    shapes = [tree for tree in drafts.trees(CHAIN, rows, children) if tree.leaves or set(tree.children) == {1}]
    for way in kept:
        first = np.concatenate(kept[way])[:, 0]
        found = {}
        for tree in shapes:
            pair = way in differ
            if pair and tree.children[0] != 2:
                continue
            tokens, passes, extra = sum(part.sum(axis=0) for part in walk(way, tree))
            checked = tree.checked - 1 + extra / passes if pair else tree.checked
            entry = {'children': tree.children, 'checked': float(checked), 'tokens_per_pass': float(tokens / passes)}
            key = tree.checked
            if key not in found or entry['tokens_per_pass'] > found[key][1]['tokens_per_pass']:
                found[key] = tree, entry
        for tree, entry in found.values():
            sides = np.stack([blocks('alone', tree), blocks(way, tree)])
            entry['gain_over_alone'] = float(np.divide(*sides[1].sum(axis=0)) / np.divide(*sides[0].sum(axis=0)) - 1)
            entry['interval'] = drafts.interval(sides)[1]
        report['ways'][way] = {'first_kept': first.mean(axis=0).tolist()[:2],
                               'trees': [entry for _, (_, entry) in sorted(found.items())]}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('texts', type=Path, help='folder that fidelity.py texts wrote')
    parser.add_argument('target', type=Path, help="folder with the target's top20.tsv or logits.f32")
    parser.add_argument('block', type=Path, help='record of the draft that chooses the first guess')
    parser.add_argument('rest', type=Path, help='record of the DFlash2 draft')
    parser.add_argument('--rule', choices=['sampled', 'greedy'], default='sampled')
    parser.add_argument('--block-top-p', type=float, default=0.9)
    parser.add_argument('--rest-top-p', type=float, default=0.9)
    args = parser.parse_args(argv)
    report = score(drafts.read_texts(args.texts), drafts.read_target(args.target), drafts.read_draft(args.block),
                   drafts.read_draft(args.rest), args.rule, block_cut=args.block_top_p, rest_cut=args.rest_top_p)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()

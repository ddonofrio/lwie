"""Compare two records of one draft, such as LWIE's kernels against dflash.py.

Both are folders with sequences.txt and draft-top20.tsv. For every start and
level this counts the lines with the same candidates and the odds they share.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import drafts


def compare(expected, found, top_p=1.0):
    """What two records share over the lines of the first one, which the second must have."""
    rows = [(tokens, key) for tokens, lines in expected.items() for key in lines]
    missing = sum(key not in found.get(tokens, {}) for tokens, key in rows)
    if missing or not rows:
        raise ValueError(f'{missing} of {len(rows)} lines are missing')
    same = first = 0
    shared, starts = [], {}
    for tokens, key in rows:
        sides = [record[tokens][key] for record in (expected, found)]
        shares = [dict(zip(ids.tolist(), drafts.odds(scores[None], len(ids), top_p)[0])) for ids, scores in sides]
        equal = shares[0].keys() == shares[1].keys()
        same += equal
        first += sides[0][0][0] == sides[1][0][0]
        starts[tokens, key[0]] = starts.get((tokens, key[0]), True) and equal
        shared.append(sum(min(share, shares[1].get(token, 0)) for token, share in shares[0].items()))
    return {'lines': len(rows), 'same_candidates': same / len(rows), 'starts': len(starts),
            'starts_with_all_the_same': sum(starts.values()) / len(starts), 'same_first': first / len(rows),
            'shared_odds': {'mean': float(np.mean(shared)), 'percentile_1': float(np.percentile(shared, 1)),
                            'least': float(np.min(shared))}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected', type=Path)
    parser.add_argument('found', type=Path)
    parser.add_argument('--top-p', type=float, default=1.0, help='cut of the odds, best candidates first')
    args = parser.parse_args(argv)
    print(json.dumps(compare(drafts.read_draft(args.expected), drafts.read_draft(args.found), args.top_p), indent=2))


if __name__ == '__main__':
    main()

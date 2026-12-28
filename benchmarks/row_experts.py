"""Count the new experts that each row of a verify pass brings, by its place in the tree.

It needs recorded routes and no device. See modules/apple-m5-pro/qwen4/row-price.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

BLOCKS, EXPERTS, USED = 40, 256, 8
ROWS = 16
ABOVE = 2  # Rows of the pass over the one that the two children follow
DEEPEST = 5  # Rows between the first child and the last one that counts
COUNTED = 9  # Later rows take the difference of this one
# In the trees that the verify pass times, these rows have no sibling before them.
TIMED_ALONE = (2, 3, 6)


def read(folder):
    """The sequences of a record: tokens, and rows x blocks x experts as flags."""
    folder = Path(folder)
    texts = [np.array(line.split(), dtype=int) for line in (folder / 'sequences.txt').read_text().splitlines()]
    routes = np.fromfile(folder / 'experts.u16', '<u2').reshape(-1, BLOCKS, USED).astype(int)
    if sum(map(len, texts)) != len(routes):
        raise ValueError(f'{folder} has routes of {len(routes)} tokens and texts of {sum(map(len, texts))}')
    used = np.zeros((len(routes), BLOCKS, EXPERTS), bool)
    np.put_along_axis(used, routes, True, axis=2)
    ends = np.cumsum([len(text) for text in texts])
    return [(text, used[end - len(text):end]) for text, end in zip(texts, ends)]


def fork(texts, branch):
    """The text that a refused branch left and the first token of its own."""
    def common(text):
        size = min(len(text), len(branch))
        other = np.flatnonzero(text[:size] != branch[:size])
        return int(other[0]) if len(other) else size
    shared = [common(text) for text, _ in texts]
    best = int(np.argmax(shared))
    return best, shared[best]


def added(rows, row):
    """The experts of `row` in each block that no row of `rows` has."""
    return (row & ~rows.any(axis=0)).sum(axis=1)


def places(text, branch, start):
    """For each number of rows, the new experts of a row that goes on with the kept
    chain, and of a second child inside it, by block.

    The rows before are the kept chain. Both are means over where the two children
    stand in it. `branch` and `text` part at token `start`.
    """
    found = {}
    for rows in range(3, COUNTED + 1):
        alone, beside = [], []
        for deep in range(1, min(rows - 2, DEEPEST) + 1):
            above = rows - 2 - deep
            if above > ABOVE or start - 1 - above < 0 or start + deep >= len(text):
                continue
            chain = text[start - 1 - above:start + deep]
            alone.append(added(chain, text[start + deep]))
            beside.append(added(chain, branch[start]))
        if alone:
            found[rows] = np.mean(alone, axis=0), np.mean(beside, axis=0)
    return found


def count(texts, branches):
    """By rows: the figures of every branch, alone and beside, by block."""
    found = {}
    for tokens, routes in branches:
        best, start = fork(texts, tokens)
        if start >= len(tokens):
            continue
        for rows, pair in places(texts[best][1], routes, start).items():
            found.setdefault(rows, []).append(pair)
    return {rows: np.array(pairs) for rows, pairs in found.items()}


def table(counts):
    """Mean new experts a block by row, alone and beside, and their difference with its error."""
    lines = {}
    for rows, pairs in counts.items():
        means = pairs.mean(axis=2)
        apart = means[:, 0] - means[:, 1]
        lines[rows] = (*means.mean(axis=0), apart.mean(), apart.std(ddof=1) / len(apart) ** .5)
    return lines


def prices(apart, expert):
    """Milliseconds that a row alone and one beside a sibling take more than the row at
    their place in the timed trees, for the rows from the second on.

    `apart` has the difference in new experts by row, and `expert` the milliseconds of
    a new expert in all blocks.
    """
    own = [expert * apart.get(min(row, COUNTED), 0.0) for row in range(2, ROWS + 1)]
    timed = [row in TIMED_ALONE for row in range(2, ROWS + 1)]
    return [0.0 if alone else price for price, alone in zip(own, timed)], [0.0 - price if alone else 0.0 for price, alone in zip(own, timed)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('texts', help='record of the kept texts')
    parser.add_argument('branches', help='record of the refused branches of those texts')
    parser.add_argument('--expert', type=float, default=0.23, help='milliseconds of a new expert in all blocks')
    options = parser.parse_args()
    lines = table(count(read(options.texts), read(options.branches)))
    print('row\talone\tbeside\tdifference\terror')
    for rows, line in lines.items():
        print(rows, *(f'{value:.2f}' for value in line), sep='\t')
    alone, beside = prices({rows: line[2] for rows, line in lines.items()}, options.expert)
    print(json.dumps({'alone': [round(price, 3) for price in alone], 'beside': [round(price, 3) for price in beside]}))


if __name__ == '__main__':
    main()

"""Do the target's odds after a refused guess help the next cycle's first guess? (issue 140)

Usage: score.py refused-rows.txt, with forks.json beside this file. forks.json holds, at the same places, the
target's true odds and the draft's scores for that guess. Prints the share of a first guess that is kept,
sum of min(p, q). Fits leave out the text that they are scored on. Reads only.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np

forks = json.loads((Path(__file__).parent / 'forks.json').read_text())
rows = {}
for line in open(sys.argv[1]):
    name, _, *pairs = line.split()
    rows[int(name)] = {int(i): float(s) for i, s in (pair.split(':') for pair in pairs)}
assert len(rows) == len(forks) == 80


def soft(x):
    x = np.exp(x - x.max()); return x / x.sum()


P, D, W, texts = [], [], [], np.array([f['text'] for f in forks])
for f in forks:
    p, ids = dict(f['p']), [i for i, _ in f['d']]
    P.append([p.get(i, 0) for i in ids]); D.append([s for _, s in f['d']])
    row = rows[f['s']]; top = max(row.values())
    W.append([row.get(i, -np.inf) - top for i in ids])
P, D, W = map(np.array, (P, D, W))


def kept(flat, weight, floor, keep=None):
    q = np.array([soft(flat * d + weight * np.maximum(w, floor)) for d, w in zip(D, W)])
    if keep is not None:  # only where the draft's best guess is less sure than this
        own = np.array([soft(0.75 * d) for d in D])
        q = np.where((own.max(1) < keep)[:, None], q, own)
    return np.minimum(P, q).sum(1)


base = kept(0.75, 0, 0)
grid = list(itertools.product([.25, .5, .6, .75, .9, 1], [0, .05, .1, .2, .3, .5, .75, 1], [-4, -6, -8, -12], [None]))
table = np.array([kept(*g) for g in grid])
alone = np.array([i for i, g in enumerate(grid) if g[1] == 0])
def fitted(among):
    out = np.zeros(80); chosen = []
    for t in range(4):
        best = among[table[among][:, texts != t].mean(1).argmax()]
        out[texts == t] = table[best, texts == t]; chosen.append(grid[best][:3])
    return out, chosen
rng = np.random.default_rng(0); draw = rng.integers(0, 80, (4000, 80))
def show(name, x, note=''):
    low, high = np.percentile((x - base)[draw].mean(1), [2.5, 97.5])
    print(f'{name:44} kept {x.mean():.4f}  against the draft {(x - base).mean():+.4f} ({low:+.4f} to {high:+.4f})', note)
show('draft x 0.75 (the loop today)', base)
own, chosen = fitted(alone); show('draft, factor fitted', own, chosen)
both, chosen = fitted(np.arange(len(grid))); show('draft and refused row, fitted', both, chosen)
show('best in hindsight', table[table.mean(1).argmax()], grid[table.mean(1).argmax()][:3])
show('refused row alone', kept(0, 1, -12))
show('most that 16 candidates allow', P.sum(1))
print('of the text\'s own token: in the refused row', np.mean([f['next'] in rows[f['s']] for f in forks]),
      '; its best token is it', np.mean([max(rows[f['s']], key=rows[f['s']].get) == f['next'] for f in forks]),
      '; the draft\'s best is it', np.mean([f['d'][0][0] == f['next'] for f in forks]))

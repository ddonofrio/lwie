"""Finds the stage that moves the first choices between passes of one row and of eight.

    python stages.py reduce FIDELITY.py DUMP OUT.npz
    python stages.py report FOLDER

`reduce` keeps the 20 best tokens and scores of each position of a dump of
`plain_step score`, so the dump, 4 GB, can go. `report` reads `STAGE-1.npz` and
`STAGE-8.npz` of every arm that `stages.sh` ran. An arm computes its stage in registers, in
one way for every number of rows, so what still differs comes from the other stages. `none`
is the engine as it is and `all` has every stage in registers. The report also writes
`differing.tsv`: each position of `none` whose first choice differs, with both scores.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np

BEST, RUN, DRAWS = 20, 64, 10000


def reduce(tool, dump, out):
    spec = importlib.util.spec_from_file_location('fidelity', tool)
    fidelity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fidelity)
    _, rows, logits = fidelity.read_dump(Path(dump))
    places = sorted(rows)
    ids, scores = [], []
    for place in places:
        row = np.asarray(logits[rows[place]])
        best = np.argpartition(-row, BEST)[:BEST]
        # Of two equal scores the lower token comes first, as `argmax` has it.
        best = best[np.lexsort((best, -row[best]))]
        ids.append(best)
        scores.append(row[best])
    np.savez(out, places=np.array(places), ids=np.array(ids), scores=np.array(scores))


def interval(values, texts):
    """95%, of the mean over runs of 64 neighbors, which are drawn again."""
    runs = np.array([values[texts == text][at:at + RUN].mean() for text in np.unique(texts)
                     for at in range(0, (texts == text).sum(), RUN)])
    drawn = runs[np.random.default_rng(1).integers(len(runs), size=(DRAWS, len(runs)))].mean(1)
    return np.percentile(drawn, [2.5, 97.5])


def report(folder):
    folder = Path(folder)
    arms = sorted({path.stem.rsplit('-', 1)[0] for path in folder.glob('*-8.npz')}, key=lambda arm: (arm != 'none', arm != 'all', arm))
    assert arms[:1] == ['none'], 'the run of the engine as it is comes first'
    read = {(arm, rows): dict(np.load(folder / f'{arm}-{rows}.npz')) for arm in arms for rows in (1, 8)}
    places = read['none', 1]['places']
    assert all((found['places'] == places).all() for found in read.values()), 'the runs scored other positions'
    texts = places[:, 0]
    moved = {arm: read[arm, 1]['ids'][:, 0] != read[arm, 8]['ids'][:, 0] for arm in arms}
    print('in registers\tpositions\tdiffer, 1 against 8 rows\t%\tless than none, points\tlow\thigh\t1 row against none\t8 rows against none')
    for arm in arms:
        gain = 100 * (moved['none'].astype(float) - moved[arm])
        low, high = interval(gain, texts)
        own = [int((read[arm, rows]['ids'][:, 0] != read['none', rows]['ids'][:, 0]).sum()) for rows in (1, 8)]
        print(arm, len(places), int(moved[arm].sum()), f'{100 * moved[arm].mean():.2f}', f'{gain.mean():+.2f}', f'{low:+.2f}', f'{high:+.2f}', *own, sep='\t')
    one, eight = read['none', 1], read['none', 8]

    def score(found, at, token):
        place = np.flatnonzero(found['ids'][at] == token)
        return f"{found['scores'][at][place[0]]:.4f}" if len(place) else f'under the {BEST} best'

    with open(folder / 'differing.tsv', 'w') as out:
        print('text\tposition\ttoken of 1 row\tits score at 1 row\tat 8 rows\ttoken of 8 rows\tits score at 1 row\tat 8 rows', file=out)
        for at in np.flatnonzero(moved['none']):
            first, second = one['ids'][at][0], eight['ids'][at][0]
            print(*places[at], first, score(one, at, first), score(eight, at, first), second, score(one, at, second), score(eight, at, second), sep='\t', file=out)
    gaps = one['scores'][:, 0] - one['scores'][:, 1]
    print(f"\nthe two best scores of 1 row lie apart by\tdiffer {np.median(gaps[moved['none']]):.3f}\tdo not {np.median(gaps[~moved['none']]):.3f}\tmedians")


if __name__ == '__main__':
    {'reduce': reduce, 'report': report}[sys.argv[1]](*sys.argv[2:])

"""Scores dumps against Splash, position by position, and compares the scores.

    python score.py score FIDELITY.py REFERENCE DUMP OUT.json
    python score.py report OWN.json BASE.json OTHER.json...

`score` writes the agreement at every position, so the dump, 4 GB, can go before the
next one comes. OWN is the score of Splash's other route, and 98% of its agreement is
the mark. `report` compares every other score with BASE over the same positions. Its
intervals are 95%, from a bootstrap over runs of 64 positions, because neighbors are
not independent. It draws the difference of two arms at the same positions, so in pairs.
The intervals hold for these texts and say nothing of others.
"""
import importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

PASS, RUN, DRAWS = 0.98, 64, 4000
COUNTS = {'same_top': 'first', 'overlap': 'odds'}


def one(job):
    tool, reference, dump, name = job
    spec = importlib.util.spec_from_file_location('fidelity', tool)
    fidelity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fidelity)
    assert fidelity.PASS == PASS
    part = dump / name
    dump = part if part.is_dir() else dump
    scores = fidelity.compare_text(reference / name, dump)
    # The first choice itself too, to count where two arms differ.
    (tokens,), _, _ = fidelity.read_dump(reference / name)
    sequences, rows, logits = fidelity.read_dump(dump)
    return name, [{**row, 'top': int(logits[rows[sequences.index(tokens), row['prefix']]].argmax())} for row in scores]


def interval(values):
    runs = np.array([np.mean(values[at:at + RUN]) for at in range(0, len(values), RUN)])
    draws = np.random.default_rng(1).integers(len(runs), size=(DRAWS, len(runs)))
    return np.percentile(runs[draws].mean(1), [2.5, 97.5])


def every(scores, count):
    return np.array([float(row[count]) for rows in scores.values() for row in rows])


def score(tool, reference, dump, out):
    reference, dump = Path(reference), Path(dump)
    names = [text['name'] for text in json.loads((reference / 'texts.json').read_text())]
    with ProcessPoolExecutor(4) as pool:
        scores = dict(pool.map(one, [(tool, reference, dump, name) for name in names]))
    Path(out).write_text(json.dumps(scores) + '\n')


def report(own, base, *others):
    read = {Path(path).stem: json.loads(Path(path).read_text()) for path in (own, base, *others)}
    print('score\ttext\tpositions\tfirst choices\todds\tKL mean\tKL largest')
    for name, scores in read.items():
        for part, rows in [('all', [row for rows in scores.values() for row in rows]), *scores.items()]:
            first, odds, kl = (np.array([float(row[count]) for row in rows]) for count in ('same_top', 'overlap', 'kl'))
            print(f'{name}\t{part}\t{len(rows)}\t{100 * first.mean():.2f}%\t{100 * odds.mean():.2f}%\t{kl.mean():.4f}\t{kl.max():.2f}')
    own, base = Path(own).stem, Path(base).stem
    marks = {count: PASS * every(read[own], count).mean() for count in COUNTS}
    print('mark\t\t\t' + '\t'.join(f'{100 * mark:.2f}%' for mark in marks.values()))
    for name in read:
        if name == own:
            continue
        passed = [title for count, title in COUNTS.items() if every(read[name], count).mean() >= marks[count]]
        print(f"{name}\t{'passes on ' + ' and '.join(passed) if passed else 'FAILS'}")
        if name == base:
            continue
        for count, title in COUNTS.items():
            values = every(read[name], count) - every(read[base], count)
            low, high = interval(values)
            print(f'{name} less {base}\t{title}\t{100 * values.mean():+.2f} points ({100 * low:+.2f} to {100 * high:+.2f})')


if __name__ == '__main__':
    {'score': score, 'report': report}[sys.argv[1]](*sys.argv[2:])

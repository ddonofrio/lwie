"""Scores dumps against Splash and against each other, position by position.

    python score.py FIDELITY.py REFERENCE OWN-OR-- OUT.json NAME=DUMP...

OWN is Splash's other route, whose agreement sets the marks (98% of it). Every later
dump is also compared with the first one, over the same positions. Intervals are 95%, from a
bootstrap over runs of 64 positions, because neighbors are not independent.
"""
import importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

tool, reference, own, out, *named = sys.argv[1:]
spec = importlib.util.spec_from_file_location('fidelity', tool)
fidelity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fidelity)
reference = Path(reference)
texts = json.loads((reference / 'texts.json').read_text())
RUN, DRAWS = 64, 4000


def one(job):
    name, folder = job
    part = Path(folder) / name
    return fidelity.compare_text(reference / name, part if part.is_dir() else Path(folder))


def interval(values):
    runs = np.array([np.mean(values[at:at + RUN]) for at in range(0, len(values), RUN)])
    draws = np.random.default_rng(1).integers(len(runs), size=(DRAWS, len(runs)))
    return np.percentile(runs[draws].mean(1), [2.5, 97.5])


if __name__ == '__main__':
    dumps = ([('splash-own', own)] if own != '-' else []) + [tuple(item.split('=', 1)) for item in named]
    with ProcessPoolExecutor(4) as pool:
        scores = {name: list(pool.map(one, [(text['name'], folder) for text in texts])) for name, folder in dumps}
    report = {name: {'overall': fidelity.summarize([item for text in found for item in text]),
                     'texts': {text['name']: fidelity.summarize(rows) for text, rows in zip(texts, found)}}
              for name, found in scores.items()}
    if own != '-':
        report['marks'] = {count: fidelity.PASS * report['splash-own']['overall'][count] for count in ('same_top', 'overlap')}
    base = named[0].split('=', 1)[0]
    for name, _ in [item.split('=', 1) for item in named[1:]]:
        difference = {}
        for count in ('same_top', 'overlap'):
            values = np.array([float(a[count]) - float(b[count]) for x, y in zip(scores[name], scores[base]) for a, b in zip(x, y)])
            difference[count] = {'mean': float(values.mean()), 'interval': interval(values).tolist()}
        report[f'{name} less {base}'] = difference
    Path(out).write_text(json.dumps(fidelity.finite({**report, 'positions': scores}), indent=1) + '\n')
    for name, item in report.items():
        if 'overall' not in item:
            print(name, json.dumps(item))
            continue
        for part, row in [('all', item['overall']), *item['texts'].items()]:
            print(f"{name}\t{part}\t{row['positions']}\tfirst {100 * row['same_top']:.2f}%\todds {100 * row['overlap']:.2f}%"
                  f"\tkl mean {row['kl_mean']:.4f} max {row['kl_max']:.2f}")

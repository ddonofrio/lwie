"""Judges `state_joined` and `rounded_blocks`, each alone and both together.

    python forms.py same FIRST.jsonl SECOND.jsonl
    python forms.py report RESULTS

`same` fails if two captures of Splash differ. `report` reads the batches that ended
whole and applies the rule that README.md states, written before the run.

Four arms hold each form on and off, with the other one on and off. So the effect of a
form is a mean over two pairs of arms, and over replies and prompt rows. The rounding of
each arm moves its near ties in its own way, and that mean has less of it than one pair.
"""
import json, sys
from pathlib import Path
import numpy as np
from more import interval
from score import COUNTS, PASS, RUN

ROUTES = {'replies': '', 'prompt rows': 'chunks_'}
ARMS = ('base', 'joined', 'rounded', 'both')
# What each arm counts in an effect.
EFFECTS = {'state_joined': (-.5, .5, -.5, .5), 'rounded_blocks': (-.5, -.5, .5, .5)}
TOGETHER = {'both less neither': (-1, 0, 0, 1), 'what they do only together': (1, -1, -1, 1)}
ROOM = 0.005


def same(first, second):
    dumps = [{line['text']: line['sha256'] for line in map(json.loads, Path(path).read_text().splitlines())}
             for path in (first, second)]
    print('Splash gave the same dumps' if dumps[0] == dumps[1] else 'Splash gave other dumps')
    return dumps[0] != dumps[1]


def report(results):
    batches = [batch for batch in sorted(Path(results).glob('scores-more-*')) if (batch / 'whole').exists()]
    assert batches, 'no batch has ended'
    print('batches', *(batch.name for batch in batches), sep='\t')

    def read(name):
        """Each count as texts by runs of 64 positions."""
        texts = [rows for batch in batches for _, rows in sorted(json.loads((batch / f'{name}.json').read_text()).items())]
        return {count: np.array([[float(row[count]) for row in rows] for rows in texts])
                .reshape(len(texts), -1, RUN).mean(2) for count in COUNTS}

    own = read('splash')
    tables = {(route, arm): read(before + arm) for route, before in ROUTES.items() for arm in ARMS}

    def show(*fields, values, level):
        low, high = interval(values, level)
        print(*fields, f'{100 * values.mean():+.2f}', f'{100 * low:+.2f}', f'{100 * high:+.2f}', sep='\t')
        return low, high

    print('\nGATE: points over the mark, 95%\narm\troute\tcount\tagreement %\tmark %\tmargin\tlow\thigh')
    failed = set()
    for (route, arm), found in tables.items():
        margins = {count: found[count] - PASS * own[count] for count in COUNTS}
        for count, short in COUNTS.items():
            show(arm, route, short, f'{100 * found[count].mean():.2f}', f'{100 * PASS * own[count].mean():.2f}',
                 values=margins[count], level=95)
        if all(margin.mean() < 0 for margin in margins.values()):
            failed.add((route, arm))
        print(arm, route, 'FAILS' if (route, arm) in failed else 'passes', sep='\t')

    def effect(weights, routes, count):
        return sum(weight * tables[route, arm][count] for route in routes for weight, arm in zip(weights, ARMS)) / len(routes)

    print('\nEFFECTS over both routes, which decide: points, 97.5%\nform\tcount\teffect\tlow\thigh')
    for form, weights in EFFECTS.items():
        ends = [show(form, short, values=effect(weights, ROUTES, count), level=97.5) for count, short in COUNTS.items()]
        alone = 'joined' if form == 'state_joined' else 'rounded'
        missed = [f'{arm} in {route}' for route in ROUTES for arm in (alone, 'both')
                  if (route, arm) in failed and (route, 'base') not in failed]
        harm, none = any(high < 0 for _, high in ends), all(low > -ROOM for low, _ in ends)
        print(form, 'HARM' if harm else 'no harm' if none else 'open, a ticket',
              f"misses the gate: {', '.join(missed)}" if missed else 'no miss of its own',
              'OFF past 2,051 tokens' if harm or missed else 'may be on', sep='\t')

    print('\nBESIDE THEM, decides nothing: points, 97.5%\nwhat\troute\tcount\teffect\tlow\thigh')
    for name, weights in {**EFFECTS, **TOGETHER}.items():
        for title, routes in [('both routes', ROUTES), *((route, [route]) for route in ROUTES)]:
            for count, short in COUNTS.items():
                if name in EFFECTS and routes is ROUTES:
                    continue
                show(name, title, short, values=effect(weights, routes, count), level=97.5)


if __name__ == '__main__':
    sys.exit({'same': same, 'report': report}[sys.argv[1]](*sys.argv[2:]))

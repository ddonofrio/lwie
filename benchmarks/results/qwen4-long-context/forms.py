"""Judges `state_joined` and `rounded_blocks`, each alone and both together.

    python forms.py same FIRST.jsonl SECOND.jsonl
    python forms.py report RESULTS
    python forms.py pair RESULTS FORM WITHOUT WITH BATCH...

`same` fails if two captures of Splash differ. `report` reads the texts that ended whole
and applies the rule that README.md states, written before the run.

`neither` alone gives the gate of a build.

`pair` applies the gate and points 2 and 3 of that rule to one form over all the named batches
together. WITHOUT and WITH are the arms of `run.sh forms` that differ in FORM alone.

With all four arms, the effect of a form is a mean over two pairs of arms, with the other
form off and on. It is also a mean over replies and prompt rows. The rounding of each arm
moves its near ties in its own way, and a mean has less of that than one pair.
"""
import json, sys
from pathlib import Path
import numpy as np
from more import interval
from score import COUNTS, PASS, RUN

ROUTES = {'replies': '', 'prompt rows': 'chunks_'}
# The forms of each arm: `state_joined`, `rounded_blocks`.
ARMS = {'neither': (0, 0), 'joined': (1, 0), 'rounded': (0, 1), 'both': (1, 1)}
FORMS = {'state_joined': 0, 'rounded_blocks': 1}
ROOM = 0.005


def same(first, second):
    dumps = [{line['text']: line['sha256'] for line in map(json.loads, Path(path).read_text().splitlines())}
             for path in (first, second)]
    print('Splash gave the same dumps' if dumps[0] == dumps[1] else 'Splash gave other dumps')
    return dumps[0] != dumps[1]


def judge(title, folders, every=ARMS, forms=FORMS):
    """One verdict over every text of these folders."""
    print(f'\n# {title}', *(folder.name for folder in folders), sep='\t')

    def load(name):
        return [rows for folder in folders for _, rows in sorted(json.loads((folder / f'{name}.json').read_text()).items())]

    def read(name):
        """Each count as texts by runs of 64 positions."""
        texts = load(name)
        return {count: np.array([[float(row[count]) for row in rows] for rows in texts])
                .reshape(len(texts), -1, RUN).mean(2) for count in COUNTS}

    base = next(iter(every))
    arms = [arm for arm in every if all((folder / f'chunks_{arm}.json').exists() for folder in folders)]
    assert len(arms) in (1, 2, 4) and base in arms, arms
    own = read('splash')
    tables = {(route, arm): read(before + arm) for route, before in ROUTES.items() for arm in arms}

    def show(*fields, values, level):
        low, high = interval(values, level)
        print(*fields, f'{100 * values.mean():+.2f}', f'{100 * low:+.2f}', f'{100 * high:+.2f}', sep='\t')
        return values.mean(), low, high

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

    print(f'\nFIRST CHOICES that differ from those of the arm {base}\narm\troute\tpositions\tdiffer')
    tops = {key: np.array([row['top'] for rows in load(ROUTES[key[0]] + key[1]) for row in rows]) for key in tables}
    for (route, arm), found in tops.items():
        if arm != base:
            print(arm, route, len(found), int((found != tops[route, base]).sum()), sep='\t')

    def effect(form, routes, count):
        def mean(on):
            chosen = [tables[route, arm][count] for route in routes for arm in arms if every[arm][forms[form]] == on]
            return sum(chosen) / len(chosen)
        return mean(1) - mean(0)

    print('\nEFFECTS: points, 97.5% over both routes and 98.75% for one\nform\troute\tcount\teffect\tlow\thigh')
    for form in forms:
        used = [arm for arm in arms if every[arm][forms[form]]]
        if not used:
            continue
        main = [show(form, 'both', short, values=effect(form, ROUTES, count), level=97.5) for count, short in COUNTS.items()]
        single = [show(form, route, short, values=effect(form, [route], count), level=98.75)
                  for route in ROUTES for count, short in COUNTS.items()]
        missed = [f'{arm} in {route}' for route in ROUTES for arm in used
                  if (route, arm) in failed and (route, base) not in failed]
        harm = any(high < 0 for _, _, high in main + single)
        none = all(low > -ROOM for _, low, _ in main) and all(point > -ROOM for point, _, _ in single)
        print(form, 'HARM' if harm else 'no harm' if none else 'open, a ticket',
              f"misses the gate: {', '.join(missed)}" if missed else 'no miss of its own',
              'OFF past 2,051 tokens' if harm or missed else 'may be on', sep='\t')

    if 'both' in arms:
        print('\nTHE PAIR less neither form: points, 98.75%\nroute\tcount\tdifference\tlow\thigh')
        ends = [show(route, short, values=tables[route, 'both'][count] - tables[route, 'neither'][count], level=98.75)
                for route in ROUTES for count, short in COUNTS.items()]
        print('the pair', 'HARM, only the better single form goes on' if any(high < 0 for _, _, high in ends) else 'shows no harm', sep='\t')


def report(results):
    folders = [folder for folder in sorted(Path(results).glob('scores-*')) if (folder / 'whole').exists()]
    longer = [folder for folder in folders if folder.name.startswith('scores-more-')]
    assert folders, 'no texts have ended'
    if longer:
        judge('32,000 tokens', longer)
    for folder in folders:
        if folder not in longer:
            judge(folder.name.removeprefix('scores-'), [folder])


def pair(results, form, without, using, *batches):
    folders = [Path(results) / f'scores-{batch}' for batch in batches]
    ended = [folder.name for folder in folders if not (folder / 'whole').exists()]
    assert folders and not ended, (ended, 'did not end whole')
    judge(f'{form} over', folders, {without: (0,), using: (1,)}, {form: 0})


if __name__ == '__main__':
    sys.exit({'same': same, 'report': report, 'pair': pair}[sys.argv[1]](*sys.argv[2:]))

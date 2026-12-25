"""Join the replays of every form: points, modeled gain before cost, break-even, memory and what is left for its run.

Usage: summary.py SCORED FORMS.json, with SCORED/{l,g}/FORM/{replay.jsonl} and SCORED/{l,g}.txt of second_opinion.py.
"""
import json, re, sys
from pathlib import Path
import numpy as np

root, forms = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
SLOT, EXPERT, DENSE = 1.703936, 2.16, 40.2   # MB: a slot of the trunk's store, a Q5_K expert, the block's dense part
CHEAP, DEAR = 0.0004, 0.00075                # ms a cycle for each slot taken: two estimates, not measured
points = {k: dict(re.findall(r'^(\S+)\s+([+-][\d.]+) points', (root / f'{k}.txt').read_text(), re.M)) for k in 'lg'}


def replay(path):
    """Speed gained by the joined arm, and the ms a cycle at which nothing is left of it."""
    arms = {}
    for line in path.open():
        row = json.loads(line)
        arms.setdefault(row['arm']['name'], []).append(np.array(row['blocks']).sum(0))
    (t0, ms0, _), (t1, ms1, c1) = (np.sum(arms[name], axis=0) for name in ('draft alone', 'joined'))
    return (t1 / ms1) / (t0 / ms0) - 1, (ms0 / t0 - ms1 / t1) * t1 / c1, ms0 / t0 * t1 / c1


print('| Form | Slots taken | Points, sampled | Greedy | Speed before cost, sampled | Greedy | Break-even ms, sampled | Greedy | Memory ms a cycle | Left for its run at 1% net, sampled | Greedy |')
print('| --- |' + ' ---: |' * 10)
for form in forms:
    name, held = form['name'], 0 if form.get('experts') == 0 else form.get('present', 256)
    size = EXPERT if not form.get('coarse') else SLOT
    slots = (held * size + DENSE) / SLOT
    found = [replay(root / k / name / 'replay.jsonl') for k in 'lg']
    left = [even - 0.01 * cycle - slots * DEAR for _, even, cycle in found]
    most = [even - 0.01 * cycle - slots * CHEAP for _, even, cycle in found]
    print(f"| {name} | {slots:.0f} | {points['l'][name]} | {points['g'][name]} | {found[0][0]:+.1%} | {found[1][0]:+.1%} | {found[0][1]:.2f} | {found[1][1]:.2f} "
          f"| {slots * CHEAP:.2f} to {slots * DEAR:.2f} | {left[0]:.2f} to {most[0]:.2f} | {left[1]:.2f} to {most[1]:.2f} |")

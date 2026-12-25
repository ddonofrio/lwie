"""Count how small the weights of the routed experts are and what each rule would leave out.

Usage: count.py OUT NAME:KIND:PROMPT:FOLDER...
FOLDER is a record of the scalar reference. It is only read, and only its sequences.txt, experts.u16
and expert-weights.f32. The tokens after PROMPT are counted. OUT gets the tables, and OUT with the
ending .json every figure. A pass of R rows is R tokens of a session that follow one another.
"""
import json
import sys
from pathlib import Path

import numpy as np

BLOCKS, EXPERTS, USED = 40, 256, 8
RULES = [('under', limit) for limit in (.01, .02, .05, .1)] + [('best', count) for count in (7, 6, 5)] + \
        [('share', share) for share in (.98, .95, .9)]
ROWS = (1, 2, 4, 8)
LIMITS = (.01, .02, .05, .1)


def kept(weights, rule, value):
    """Which experts a rule keeps. `weights` has the best first in its last axis, and the best one always stays."""
    if rule == 'under':
        result = weights >= value
    elif rule == 'best':
        result = np.broadcast_to(np.arange(weights.shape[-1]) < value, weights.shape).copy()
    else:
        # An expert is needed while those before it do not reach the share.
        result = np.cumsum(weights, -1, dtype='f8') - weights < value
    result[..., 0] = True
    return result


def distinct(experts, keep, rows):
    """The different experts of each block over all passes of `rows` tokens, and the number of passes."""
    passes = len(experts) // rows
    found = np.zeros(BLOCKS, 'i8')
    group = np.repeat(np.arange(passes), rows)[:, None] * EXPERTS
    for block in range(BLOCKS):
        keys = group + experts[:passes * rows, block]
        found[block] = np.count_nonzero(np.bincount(keys[keep[:passes * rows, block]], minlength=passes * EXPERTS))
    return found, passes


def read(folder, prompt):
    lines = (folder / 'sequences.txt').read_text().splitlines()
    if len(lines) != 1:
        raise SystemExit(f'{folder} holds {len(lines)} sequences instead of one')
    shape = (len(lines[0].split()), BLOCKS, USED)
    experts = np.fromfile(folder / 'experts.u16', '<u2').reshape(shape)[prompt:].astype('i8')
    weights = np.fromfile(folder / 'expert-weights.f32', '<f4').reshape(shape)[prompt:]
    if np.abs(weights.sum(-1, dtype='f8') - 1).max() > 1e-5 or (np.diff(weights) > 0).any():
        raise SystemExit(f'{folder}: the weights of a row do not add up to one or are not sorted')
    return experts, weights


def count(sessions):
    """The figures over some sessions, each a pair of experts and weights."""
    weights = np.concatenate([weights for _, weights in sessions])
    result = {'tokens': len(weights), 'ranks': [], 'rules': {}}
    for rank in range(USED):
        values = weights[..., rank]
        result['ranks'].append({'mean': float(values.mean(dtype='f8')), 'median': float(np.median(values)),
                                'under': [float((values < limit).mean()) for limit in LIMITS]})
    result['last_by_block'] = weights[..., -1].mean(0, dtype='f8').tolist()
    everything = [(experts, np.ones(experts.shape, bool)) for experts, _ in sessions]
    for rule, value in [('all', USED)] + RULES:
        keeps = everything if rule == 'all' else [(experts, kept(weights, rule, value)) for experts, weights in sessions]
        keep = np.concatenate([keep for _, keep in keeps])
        figures = {'left_out': float(USED * (~keep).mean()), 'weight': float((weights * ~keep).sum(dtype='f8') / keep[..., 0].size),
                   'by_block': (USED * (~keep).mean((0, 2))).tolist(), 'distinct': {}}
        for rows in ROWS:
            parts = [distinct(experts, keep, rows) for experts, keep in keeps]
            figures['distinct'][rows] = float(sum(found.sum() for found, _ in parts) / sum(passes for _, passes in parts) / BLOCKS)
        result['rules'][f'{rule} {value}'] = figures
    return result


def table(head, rows):
    lines = ['| ' + ' | '.join(head) + ' |', '| ---' + ' | ---:' * (len(head) - 1) + ' |']
    return '\n'.join(lines + ['| ' + ' | '.join(row) + ' |' for row in rows])


def show(name, figures):
    out = [f'## {name}, {figures["tokens"]:,} tokens', '',
           table(['Rank', 'Mean', 'Median'] + [f'Under {limit}' for limit in LIMITS],
                 [[str(rank + 1), f'{of["mean"]:.4f}', f'{of["median"]:.4f}'] + [f'{share:.2%}' for share in of['under']]
                  for rank, of in enumerate(figures['ranks'])]), '']
    whole = figures['rules'][f'all {USED}']['distinct']
    out.append(table(['Rule', 'Left out of 8', 'Weight left out'] + [f'Experts a block, {rows} rows' for rows in ROWS],
                     [[rule, f'{of["left_out"]:.2f}', f'{of["weight"]:.2%}'] +
                      [f'{of["distinct"][rows]:.2f} ({of["distinct"][rows] / whole[rows] - 1:+.1%})' for rows in ROWS]
                      for rule, of in figures['rules'].items()]))
    return '\n'.join(out) + '\n'


def main(out, *names):
    sessions = {}
    for name in names:
        name, kind, prompt, folder = name.split(':', 3)
        sessions[name] = (kind, read(Path(folder), int(prompt)))
    result = {}
    for kind in dict.fromkeys(kind for kind, _ in sessions.values()):
        result[kind] = count([session for of, session in sessions.values() if of == kind])
    if len(sessions) > len(result):
        result.update((name, count([session])) for name, (_, session) in sessions.items())
    Path(out).write_text('\n'.join(show(name, figures) for name, figures in result.items()))
    Path(out).with_suffix('.json').write_text(json.dumps(result) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])

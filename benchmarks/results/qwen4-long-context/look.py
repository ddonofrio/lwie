"""look.py OUT SCORE_PY : both lengths together, and where code-rust at 32k disagrees."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np
out = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('s', sys.argv[2]); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
read = lambda k, n: json.loads((out / f'scores-{k}' / f'{n}.json').read_text())
names = ['splash', 'base', 'state_rounded', 'old_attention', 'split_lists']
names += [n for n in ('first',) if all((out / f'scores-{k}' / f'{n}.json').exists() for k in ('8k', '32k'))]
two = {n: {f'{k}/{t}': r for k in ('8k', '32k') for t, r in read(k, n).items()} for n in names}
print('fields', list(next(iter(two['base'].values()))[0]))
print('BOTH LENGTHS')
for n in names:
    print(n, *(f'{c} {100 * s.every(two[n], c).mean():.2f}' for c in s.COUNTS))
for n in names[2:]:
    for other in ('base', 'old_attention'):
        if n != other:
            for c in s.COUNTS:
                d = s.every(two[n], c) - s.every(two[other], c); lo, hi = s.interval(d)
                print(f'{n} less {other} {c} {100 * d.mean():+.2f} ({100 * lo:+.2f} to {100 * hi:+.2f})')
print('CODE-RUST 32k: wrong first choices per 64 positions, and mean KL')
g = {n: two[n]['32k/code-rust'] for n in names}
print('from', *names, sep='\t')
for a in range(0, 1024, 64):
    print(a, *(f"{sum(not r['same_top'] for r in g[n][a:a + 64])}/{np.mean([r['kl'] for r in g[n][a:a + 64]]):.2f}" for n in names), sep='\t')
w = {n: {i for i, r in enumerate(g[n]) if not r['same_top']} for n in names}
for n in names[1:]:
    print(n, 'wrong', len(w[n]), 'also wrong in splash', len(w[n] & w['splash']), 'also in base', len(w[n] & w['base']))
print('KL over 1:', {n: [(i, round(r['kl'], 1)) for i, r in enumerate(g[n]) if r['kl'] > 1] for n in names})
# Splash's two routes read the first 256 scored positions in the same way, so only the
# later ones compare two routes.
print('POSITIONS 0-255 AND 256-1023')
for lengths in (('8k',), ('32k',), ('8k', '32k')):
    for title, keep in (('0-255', slice(0, 256)), ('256-1023', slice(256, 1024))):
        part = {n: {t: r[keep] for t, r in two[n].items() if t.split('/')[0] in lengths} for n in names}
        marks = {c: s.PASS * s.every(part['splash'], c).mean() for c in s.COUNTS}
        for n in names:
            values = {c: s.every(part[n], c).mean() for c in s.COUNTS}
            print('+'.join(lengths), title, n, *(f'{c} {100 * v:.2f}' for c, v in values.items()),
                  '' if title == '0-255' or n == 'splash' else f"mark {100 * marks['same_top']:.2f} {100 * marks['overlap']:.2f}")

"""Compare the f32 reference with rounding-sized changes of itself. Kept as it ran on 24 December 2026.

Usage: variants.py WORK EVIDENCE MODEL. WORK holds the checkout with variants.diff applied (source/),
its build (target-variants/) and the finished output of reference_check.py (check/).
Each block has the median, the 90th percentile, the medians of the first 20 and the last 200 rows, and the first row.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
W, E, MODEL = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
BIN = W / 'target-variants/release/examples/reference'
sys.path.insert(0, str(W / 'source/benchmarks'))
import fidelity
BLOCKS = (19, 23, 27, 31, 35)
VARIANTS = [('f32', '', 'f32'), ('int8', '', 'int8'), ('epsilon', 'epsilon', 'f32'), ('bf16', 'bf16', 'f32'), ('all', 'bf16,epsilon', 'int8')]
texts = json.loads((E / 'texts/texts.json').read_text())
rows = lambda f, b: np.fromfile(f / f'block-{b}.f32', '<f4').reshape(-1, 2048).astype('f8')
error = lambda a, b: np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
show = lambda e: [round(float(x), 4) for x in (np.median(e), np.quantile(e, .9), np.median(e[:20]), np.median(e[-200:]), e[0])]
out = W / 'variants'; out.mkdir(exist_ok=True)
for text in texts:
    name = text['name']
    if name not in ('g-code', 'g-prose'): continue
    splash = np.fromfile(E / 'run-1' / name / 'captures.f32', '<f4').reshape(-1, 5, 2048).astype('f8')
    base = out / f'{name}-f32'
    for label, variant, mode in VARIANTS:
        folder = out / f'{name}-{label}'
        subprocess.run([BIN, MODEL, W / f'check/{name}.txt', folder, '--key-values', mode, '--shortest', str(text['prompt'])],
                       check=True, env={**os.environ, 'LWIE_VARIANT': variant})
        result = {'text': name, 'variant': label}
        for i, b in enumerate(BLOCKS):
            mine = rows(folder, b)
            result[f'block {b} to Splash'] = show(error(mine[:len(splash)], splash[:, i]))
            if label != 'f32': result[f'block {b} to our f32'] = show(error(mine, rows(base, b)))
        for route in ('run-4', 'run-1'):
            s = fidelity.summarize(fidelity.compare_text(E / route / name, folder))
            result[route] = [round(s[k], 4) for k in ('same_top', 'overlap', 'kl_mean')]
        if label != 'f32':
            s = fidelity.summarize(fidelity.compare_text(base, folder))
            result['our f32'] = [round(s[k], 4) for k in ('same_top', 'overlap', 'kl_mean')]
            shutil.rmtree(folder)
        print(json.dumps(result), flush=True)
    shutil.rmtree(base)

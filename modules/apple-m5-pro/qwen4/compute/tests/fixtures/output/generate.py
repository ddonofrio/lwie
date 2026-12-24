"""Write odds.txt: rows of scores and the odds that benchmarks/fidelity.py gives them.

Run from the repository root:

    python3 modules/apple-m5-pro/qwen4/compute/tests/fixtures/output/generate.py
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, 'benchmarks')
from fidelity import distribution  # noqa: E402

random = np.random.default_rng(86)
rows = [
    random.normal(0, 3, 100),
    random.normal(0, 0.1, 100),  # nearly equal: all 20 count
    np.round(random.normal(0, 2, 100)),  # many ties, also at the cut of the 20
    np.where(random.random(100) < 0.9, -np.inf, random.normal(0, 1, 100)),  # fewer than 20 tokens
    np.concatenate([[30.0], random.normal(0, 1, 99)]),  # one token has all the mass
    np.zeros(100),
]
lines = []
for row in rows:
    row = row.astype(np.float32)
    odds = distribution(row)
    lines.append(' '.join(repr(float(score)) for score in row))
    lines.append(' '.join(f'{token}:{share!r}' for token, share in odds.items()))
(Path(__file__).parent / 'odds.txt').write_text('\n'.join(lines) + '\n')

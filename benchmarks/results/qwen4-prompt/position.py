"""Issue 177: is the changed first token at 4,000 tokens a fault or noise?

    position.py texts TOKENS OUT      writes two texts for `fidelity.py capture`
    position.py report FIDELITY SPLASH DUMP...   compares every pair of dumps

`tail` scores the prefixes 3489 to 4001. `first` starts its reply at 4000, so
Splash predicts that token from a prefill, as it does for a prompt.
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

TEXTS = {'tail': (3489, 4002), 'first': (4000, 4009)}


def texts(source, out):
    tokens = max(([int(t) for t in line.split()] for line in Path(source).read_text().splitlines()), key=len)
    out = Path(out)
    out.mkdir(parents=True)
    listed = []
    for name, (prompt, length) in TEXTS.items():
        data = np.array(tokens[:length], dtype='<u4').tobytes()
        (out / f'{name}.u32').write_bytes(data)
        listed.append({'name': name, 'kind': 'prose', 'prompt': prompt, 'reply': length - prompt,
                       'sha256': hashlib.sha256(data).hexdigest()})
    (out / 'texts.json').write_text(json.dumps(listed, indent=2))
    (out / 'sequences.txt').write_text(''.join(' '.join(map(str, tokens[:length])) + '\n' for _, length in TEXTS.values()))


def report(tool, splash, *dumps):
    spec = importlib.util.spec_from_file_location('fidelity', tool)
    fidelity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fidelity)
    rows = {}
    for name, index in (('tail', 0), ('first', 1)):
        _, found, logits = fidelity.read_dump(Path(splash) / name)
        rows.setdefault('splash', {}).update({(index, prefix): logits[row] for (_, prefix), row in found.items()})
    for dump in map(Path, dumps):
        _, found, logits = fidelity.read_dump(dump)
        rows[dump.name] = {key: logits[row] for key, row in found.items()}
    print('position 4000\ttext\tbest tokens\t791\t248044')
    for name, own in rows.items():
        for index in (0, 1):
            row = np.asarray(own[index, 4000], dtype=np.float64)
            best = ', '.join(f'{t} {row[t]:.3f}' for t in np.argsort(-row)[:3])
            print(f'{name}\t{index}\t{best}\t{row[791]:.3f}\t{row[248044]:.3f}')
    print('reference\tother\tpositions\tsame first choice\toverlap\tKL mean\tmedian\tlargest\tfirst choices that differ by over 1')
    names = list(rows)
    for i, one in enumerate(names):
        for other in names[i + 1:]:
            keys = sorted(key for key in rows[one] if key[0] == 0 and key in rows[other])
            scores = [fidelity.score(rows[one][key], rows[other][key]) for key in keys]
            clear = 0
            for key in keys:
                a, b = rows[one][key], rows[other][key]
                x, y = int(np.argmax(a)), int(np.argmax(b))
                clear += x != y and min(a[x] - a[y], b[y] - b[x]) > 1
            kl = [item['kl'] for item in scores]
            print(f"{one}\t{other}\t{len(keys)}\t{np.mean([s['same_top'] for s in scores]):.4f}\t{np.mean([s['overlap'] for s in scores]):.4f}"
                  f'\t{np.mean(kl):.4f}\t{np.median(kl):.2e}\t{max(kl):.3f}\t{clear}')


if __name__ == '__main__':
    {'texts': texts, 'report': report}[sys.argv[1]](*sys.argv[2:])

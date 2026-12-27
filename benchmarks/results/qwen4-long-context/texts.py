"""Cuts the texts for the fidelity after prompts of 8,000 and 32,000 tokens.

    python texts.py TEXTS-ISSUE-49 LONG.txt OUT

Writes OUT/8k and OUT/32k in the layout of benchmarks/fidelity.py: two texts of code
and two of prose each, with 1,024 scored tokens after the prompt. The scored part is
always from one natural text, and the context before it is whole texts or their starts.
Prints the prompts for `plain_step score`.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

source, long, out = map(Path, sys.argv[1:])
recorded = {}
for text in json.loads((source / 'texts.json').read_text()):
    path = source / f"{text['name']}.u32"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == text['sha256'], path
    recorded[text['name']] = np.fromfile(path, dtype='<u4')
print({name: len(tokens) for name, tokens in recorded.items()})
c1, c2, p1, p2 = (recorded[name] for name in ('code-1', 'code-2', 'prose-1', 'prose-2'))
rust = np.array(long.read_text().splitlines()[0].split(), dtype='<u4')
SCORED = 1024


def after(length, end, *before):
    """The start `end` of a text after so much of the others that all have `length` tokens."""
    context = np.concatenate(before)[:length - len(end)]
    assert len(context) == length - len(end), 'the context is too short'
    return np.concatenate([context, end])


def make(prompt, texts):
    folder = out / f'{prompt // 1000}k'
    folder.mkdir(parents=True)
    index, lines = [], []
    for name, tokens in texts.items():
        assert len(tokens) == prompt + SCORED, name
        data = tokens.astype('<u4').tobytes()
        (folder / f'{name}.u32').write_bytes(data)
        index.append({'name': name, 'kind': name.split('-')[0], 'prompt': prompt, 'reply': SCORED,
                      'emitted': SCORED, 'sha256': hashlib.sha256(data).hexdigest()})
        lines.append(' '.join(map(str, tokens)) + '\n')
    (folder / 'texts.json').write_text(json.dumps(index, indent=2) + '\n')
    (folder / 'sequences.txt').write_text(''.join(lines))
    print(folder.name, ','.join(str(prompt) for _ in index))


# prose-2 repeats itself from its middle on, so only its first 4,024 tokens are scored.
size = 8000 + SCORED
make(8000, {'code-1': c1[:size], 'code-2': c2[:size], 'prose-1': p1[:size], 'prose-2': after(size, p2[:4024], p1)})
size = 32000 + SCORED
make(32000, {'code-rust': rust[:size], 'code-1': after(size, c1[:9024], p1, p2, c2),
             'prose-1': after(size, p1[:9024], c1, c2, p2), 'prose-2': after(size, p2[:4024], c2, c1, p1)})

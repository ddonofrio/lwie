"""Compares groups of the scores that run.sh wrote.

    python look.py OUT

OUT holds scores-8k and scores-32k. The intervals are those of score.py.
"""
import json, sys
from pathlib import Path
import numpy as np
from score import COUNTS, PASS, every, interval

out = Path(sys.argv[1])
REPLIES = ['base', 'state_rounded', 'old_attention']
PROMPTS = ['chunks', 'chunks_rounded', 'chunks_old']
names = ['splash', *REPLIES, 'split_lists', 'first', *PROMPTS]
scores = {(length, name): json.loads((out / f'scores-{length}' / f'{name}.json').read_text())
          for length in ('8k', '32k') for name in names}
# The same tokens are scored at both lengths, after more of the other texts at 32k.
SHARED = ['code-1', 'prose-1', 'prose-2']


def values(length, name, count, texts=None, keep=slice(None)):
    rows = scores[length, name]
    return every({text: rows[text][keep] for text in texts or rows}, count)


def mean(length, group, count, **which):
    """The mean of the arms at each position, so that the noise of one arm weighs less."""
    return np.mean([values(length, name, count, **which) for name in group], axis=0)


def line(*fields, of=None):
    low, high = interval(of)
    print(*fields, f'{100 * of.mean():+.2f} ({100 * low:+.2f} to {100 * high:+.2f})', sep='\t')


print('POSITIONS WHERE THE TWO ROUTES OF SPLASH ARE THE SAME, 0-255, AND THE REST')
for length in ('8k', '32k'):
    for title, keep in (('0-255', slice(0, 256)), ('256-1023', slice(256, None))):
        for name in names:
            print(length, title, name, *(f'{100 * values(length, name, count, keep=keep).mean():.2f}' for count in COUNTS), sep='\t')
        print(length, title, 'mark', *(f"{100 * PASS * values(length, 'splash', count, keep=keep).mean():.2f}" for count in COUNTS), sep='\t')

print('THE ROWS OF THE PROMPT PASS LESS THE REPLIES, three arms each, by pairs and together')
for count, title in COUNTS.items():
    for length in ('8k', '32k'):
        for prompt, reply in zip(PROMPTS, REPLIES):
            line(length, title, f'{prompt} less {reply}', of=values(length, prompt, count) - values(length, reply, count))
        line(length, title, 'together', of=mean(length, PROMPTS, count) - mean(length, REPLIES, count))
        for text in scores[length, 'base']:
            line(length, title, text, of=mean(length, PROMPTS, count, texts=[text]) - mean(length, REPLIES, count, texts=[text]))
    line('both', title, 'together', of=np.concatenate([mean(length, PROMPTS, count) - mean(length, REPLIES, count) for length in ('8k', '32k')]))

print('32k LESS 8k OVER THE SAME SCORED TOKENS')
for count, title in COUNTS.items():
    change = {}
    for group, arms in (('splash', ['splash']), ('replies', REPLIES), ('prompt pass', PROMPTS)):
        change[group] = mean('32k', arms, count, texts=SHARED) - mean('8k', arms, count, texts=SHARED)
        line(title, group, of=change[group])
    line(title, 'prompt pass less replies', of=change['prompt pass'] - change['replies'])

print('HOW FAR ONE ARM IS FROM ANOTHER BY CHANCE: the arms alone, first choices and odds')
for length in ('8k', '32k'):
    for name in names:
        print(length, name, *(f'{100 * values(length, name, count).mean():.2f}' for count in COUNTS), sep='\t')

print('WRONG FIRST CHOICES BY HOW SURE THE ROW IS: KL of the arm under 0.05, to 0.5, over it')
for length in ('8k', '32k'):
    for name in names:
        kl, right = values(length, name, 'kl'), values(length, name, 'same_top')
        print(length, name, *(int((1 - right[(kl >= low) & (kl < high)]).sum()) for low, high in ((0, .05), (.05, .5), (.5, 1e9))), sep='\t')

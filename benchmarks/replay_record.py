"""Join the records of one set of texts into a folder for the replay of the speculation loop.

The replay (compute/examples/replay.rs) reads the texts, the target's odds along
them, every draft's scores after each of its candidates, and the first guess of
the model's own block. See qwen4-replay.md.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

import drafts


def target_rows(text, rows, first, rule):
    """(IDs, odds) of the next token after `first` known tokens and more, and how many lack the text's token."""
    ids = np.zeros((len(text.tokens) - first, drafts.TOP_K), '<u4')
    share = np.zeros(ids.shape, '<f4')
    outside = 0
    for row, known in enumerate(range(first, len(text.tokens))):
        token = text.tokens[known]
        if rule == 'greedy':
            ids[row, 0], share[row, 0] = token, 1
            continue
        best, scores = rows[known,]
        odds = drafts.odds(scores[None])[0]
        if odds[best == token].sum() > 0:
            ids[row, :len(best)], share[row, :len(best)] = best, odds
        else:
            # The text's token has to be possible.
            ids[row, 0], share[row, 0], outside = token, 1, outside + 1
    return ids, share, outside


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('texts', type=Path, help='folder that fidelity.py texts wrote')
    parser.add_argument('out', type=Path)
    parser.add_argument('--target', type=Path, help='record of the target. Without it the texts are greedy')
    parser.add_argument('--draft', nargs='+', required=True, metavar='NAME=FOLDER',
                        help='folders that draft_lattices.py wrote')
    parser.add_argument('--block', type=Path, help="record of the model's own block")
    args = parser.parse_args(argv)
    lattices = {name: Path(folder) for name, _, folder in (item.partition('=') for item in args.draft)}
    spans = {name: {text['name']: text['starts'] for text in json.loads((folder / 'lattices.json').read_text())['texts']}
             for name, folder in lattices.items()}
    target = drafts.read_target(args.target) if args.target else {}
    block = drafts.read_draft(args.block) if args.block else {}
    args.out.mkdir(parents=True)
    index = []
    for text in drafts.read_texts(args.texts):
        tokens = tuple(text.tokens)
        first, count = spans[next(iter(spans))][text.name]
        if any(found[text.name] != [first, count] for found in spans.values()):
            raise ValueError(f'{text.name}: the drafts have different starts')
        # A pass after the last start can keep every guess and give one more token.
        end = min(len(tokens), first + count + 7)
        text.tokens = text.tokens[:end]
        rows = target.get(tokens, {})
        ids, share, outside = target_rows(text, rows, first, 'sampled' if args.target else 'greedy')
        np.array(text.tokens, '<u4').tofile(args.out / f'{text.name}.tokens.u32')
        ids.tofile(args.out / f'{text.name}.target.ids.u32')
        share.tofile(args.out / f'{text.name}.target.odds.f32')
        for name, folder in lattices.items():
            for kind in ('ids.u32', 'scores.u16'):
                shutil.copy(folder / f'{text.name}.{kind}', args.out / f'{text.name}.{name}.{kind}')
        if block:
            guesses = [block[tokens][start, 1] for start in range(first, first + count)]
            np.array([ids for ids, _ in guesses], '<u4').tofile(args.out / f'{text.name}.block.ids.u32')
            np.array([scores for _, scores in guesses], '<f4').tofile(args.out / f'{text.name}.block.scores.f32')
        index.append({'name': text.name, 'kind': text.kind, 'prompt': text.prompt, 'first': first, 'starts': count,
                      'outside': outside})
    (args.out / 'record.json').write_text(json.dumps({
        'temperature': 1 if args.target else 0, 'drafts': list(lattices), 'block': bool(block), 'texts': index}, indent=1) + '\n')


if __name__ == '__main__':
    main()

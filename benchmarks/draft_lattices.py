"""Write the scores of a DFlash2 draft's candidates after every candidate before them.

drafts.py reads what a draft guesses after the text's own tokens. A replay of the
speculation loop also needs the guesses after tokens that the text did not take.
The 16 candidates of a level are the same in both cases, so this tool takes them
from the recorded draft-top20.tsv and only runs the draft up to its last rows.
See qwen4-drafts.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import dflash
import drafts

LEVELS = dflash.ROWS - 1
STEP = 1024  # Codes per unit of score


def pairs(draft, before, keys, ids):
    """The selector's score of each candidate after each token of `before`: [.., before, candidate]."""
    prefix = 'candidate_selector.'
    left = draft.tensor(prefix + 'predecessor_codebook', before) * keys[..., None, :]
    return left @ draft.tensor(prefix + 'successor_codebook', ids).swapaxes(-1, -2)


def lattice(draft, rows, ids, scores, tokens, starts):
    """The candidates in the draft's own order, and [start, level, candidate before, candidate] scores.

    `scores` come after the text's tokens, and `ids` are in their order. The loop gets
    the candidates in the order of the head's scores alone. The first level follows
    the known token, so only its first place has scores.
    """
    keys = rows @ draft.matrix('candidate_selector.hidden_projection').T
    before = np.asarray(tokens)[np.asarray(starts)[:, None] - 1 + np.arange(LEVELS)]
    alone = scores - pairs(draft, before[..., None], keys, ids)[:, :, 0]
    order = np.argsort(-alone, axis=-1, kind='stable')
    ids, scores, alone = (np.take_along_axis(values, order, -1) for values in (ids, scores, alone))
    found = np.zeros((*ids.shape, ids.shape[-1]), np.float32)
    found[:, 0, 0] = scores[:, 0]
    found[:, 1:] = alone[:, 1:, None] + pairs(draft, ids[:, :-1], keys[:, 1:], ids[:, 1:])
    return ids, found


def encode(scores):
    """Distances below the best score of a row, in steps of 1/1024. Only they decide the odds."""
    below = scores.max(axis=-1, keepdims=True) - scores
    return np.minimum(np.rint(below * STEP), 65535).astype('<u2')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='first GGUF file of the target')
    parser.add_argument('draft', type=Path, help='folder with the DFlash2 config.json and safetensors')
    parser.add_argument('texts', type=Path, help='folder that fidelity.py texts wrote')
    parser.add_argument('captures', type=Path, help='folder that fidelity.py capture --captures wrote')
    parser.add_argument('record', type=Path, help='folder that dflash.py wrote for the same draft and texts')
    parser.add_argument('out', type=Path)
    args = parser.parse_args(argv)
    draft = dflash.Draft(args.draft)
    embed, _, _ = dflash.open_target(args.model)
    width = draft.config['hidden_size'] * len(draft.flash['target_layer_ids'])
    record = drafts.read_draft(args.record)
    args.out.mkdir(parents=True)
    index = []
    for text in drafts.read_texts(args.texts):
        guesses = record[tuple(text.tokens)]
        starts = sorted(start for start, level in guesses if level == 1)
        captures = np.fromfile(args.captures / text.name / 'captures.f32', dtype='<f4').reshape(-1, width)
        ids, scores = (np.array([[guesses[start, level][part] for level in range(1, LEVELS + 1)] for start in starts])
                       for part in (0, 1))
        rows = dflash.guess_rows(draft, embed, text.tokens, captures, starts)
        ids, found = lattice(draft, rows, ids, scores.astype(np.float32), text.tokens, starts)
        ids.astype('<u4').tofile(args.out / f'{text.name}.ids.u32')
        encode(found).tofile(args.out / f'{text.name}.scores.u16')
        index.append({'name': text.name, 'kind': text.kind, 'prompt': text.prompt, 'starts': [starts[0], len(starts)]})
        if starts != list(range(starts[0], starts[0] + len(starts))):
            raise ValueError(f'{text.name}: the record skips a start')
        print(f'{text.name}: {len(starts)} starts', flush=True)
    (args.out / 'lattices.json').write_text(json.dumps({'step': STEP, 'levels': LEVELS, 'texts': index}, indent=1) + '\n')


if __name__ == '__main__':
    main()

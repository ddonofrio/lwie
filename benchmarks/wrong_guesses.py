"""Write sequences that leave a text with guesses the model did not take.

Issue #49 compares the experts of accepted rows with those of refused ones. Each
line is a text up to a start, then the seven guesses of DFlash2 from there, each
after its own guess before. The first one differs from the text's token. The
lines alternate between the texts, so any first part of the file is balanced.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import dflash


def spread(starts, count):
    """`count` of the starts, evenly spaced and in an order that covers the range early."""
    picked = np.unique(np.linspace(0, len(starts) - 1, min(count, len(starts))).round().astype(int))
    # Reversing the bits of each place visits halves, then quarters, and so on.
    bits = max(1, int(len(picked) - 1).bit_length())
    order = sorted(range(len(picked)), key=lambda place: int(f'{place:0{bits}b}'[::-1], 2))
    return [starts[picked[place]] for place in order]


def branches(tokens, starts, guesses, count):
    """The chosen sequences, from the starts whose first guess is not the text's token."""
    wrong = {start: guess for start, guess in zip(starts, guesses) if guess[0] != tokens[start]}
    return [tokens[:start] + list(map(int, wrong[start])) for start in spread(list(wrong), count)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='first GGUF file of the target')
    parser.add_argument('draft', type=Path, help='folder with the DFlash2 config.json and safetensors')
    parser.add_argument('texts', type=Path, help='folder that fidelity.py texts wrote')
    parser.add_argument('captures', type=Path, help='folder that fidelity.py capture --captures wrote')
    parser.add_argument('out', type=Path, help='new file of sequences')
    parser.add_argument('--each', type=int, default=50, help='sequences from each text')
    parser.add_argument('--within', type=int, default=512, help='use the first reply tokens only, to keep the lines short')
    args = parser.parse_args(argv)
    draft = dflash.Draft(args.draft)
    embed, head, size = dflash.open_target(args.model)
    width = draft.config['hidden_size'] * len(draft.flash['target_layer_ids'])
    found = []
    for text in json.loads((args.texts / 'texts.json').read_text()):
        tokens = np.fromfile(args.texts / f"{text['name']}.u32", dtype='<u4').astype(np.int64).tolist()
        captures = np.fromfile(args.captures / text['name'] / 'captures.f32', dtype='<f4').reshape(-1, width)
        first = text['prompt'] + 1
        starts = range(first, min(len(captures) + 1, len(tokens) - 1, first + args.within - 1) + 1)
        guesses = dflash.chain(draft, *dflash.candidates(draft, embed, head, size, tokens, captures, starts),
                               tokens, starts)
        found.append(branches(tokens, starts, guesses, args.each))
        print(f"{text['name']}: {len(found[-1])} sequences", flush=True)
    with args.out.open('x') as file:
        for line in itertools.chain.from_iterable(itertools.zip_longest(*found)):
            if line:
                file.write(' '.join(map(str, line)) + '\n')


if __name__ == '__main__':
    main()

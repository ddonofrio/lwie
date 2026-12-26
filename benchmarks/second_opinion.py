"""Score forms of the model's own block as a second opinion on the draft's first guess.

Reads a folder of replay_record.py and the output of the example `second_opinion`.
See qwen4-replay.md.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from guess_odds import CANDIDATES, TOP, Text, fit, from_best, kept, softmax

# Edges of the draft's odds for its best first guess.
SURE = [0.0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.01]
NO_EXPERT = 2 ** 32 - 1


def common(target, odds):
    return np.minimum(target, odds).sum(axis=1)


def joined(text, scores):
    """The two scores of each candidate, the target's odds and the draft's, for every start of the first level."""
    starts, _, draft, target = text.places(0)
    return np.stack([from_best(draft), from_best(scores[starts])], axis=-1), target, softmax(draft)


def judge(texts, forms):
    """For a form's scores of every text: gains by text, weights from all texts, and gains by how sure the draft is."""
    data = [joined(text, scores) for text, scores in zip(texts, forms)]
    gains, changes, sure = [], [], []
    for out, (inputs, target, draft) in enumerate(data):
        rest = [entry for index, entry in enumerate(data) if index != out]
        weights = fit(np.concatenate([entry[0] for entry in rest]), np.concatenate([entry[1] for entry in rest]))
        change = common(target, softmax(inputs @ weights)) - common(target, draft)
        gains.append(change.mean())
        changes.append(change)
        sure.append(draft.max(axis=1))
    weights = fit(np.concatenate([entry[0] for entry in data]), np.concatenate([entry[1] for entry in data]))
    change, band = np.concatenate(changes), np.digitize(np.concatenate(sure), SURE) - 1
    spread = [((band == at).mean(), change[band == at].sum() / len(change)) for at in range(len(SURE) - 1)]
    return {'gains': gains, 'weights': weights.tolist(), 'spread': spread}


def concentration(experts):
    """The share of uses that the 16, 32, 64 and 128 most used experts of other texts take, by text."""
    shares = []
    for out, used in enumerate(experts):
        other = np.concatenate([entry for index, entry in enumerate(experts) if index != out])
        order = np.bincount(other[other != NO_EXPERT], minlength=256).argsort()[::-1]
        uses = np.bincount(used[used != NO_EXPERT], minlength=256)
        shares.append([uses[order[:count]].sum() / uses.sum() for count in (16, 32, 64, 128)])
    return np.mean(shares, axis=0)


def write(record, folder, names, texts, forms, weights, arm=None):
    """A record for the replay whose block entries are a form's scores of the 16 candidates, and its arms."""
    folder.mkdir(parents=True)
    for path in record.iterdir():
        if '.block.' not in path.name:
            shutil.copy(path, folder / path.name)
    for name, text, scores in zip(names, texts, forms):
        ids = np.full((len(scores), TOP), 2 ** 32 - 1, '<u4')
        ids[:, :CANDIDATES] = text.ids[:, 0]
        padded = np.full((len(scores), TOP), -1e4, '<f4')
        padded[:, :CANDIDATES] = scores
        ids.tofile(folder / f'{name}.block.ids.u32')
        padded.tofile(folder / f'{name}.block.scores.f32')
    arm = arm or {}
    (folder / 'arms.json').write_text(json.dumps([{'name': 'draft alone', **arm}, {'name': 'joined', 'product': [*weights, 0.0], **arm}]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('record', type=Path, help='folder of replay_record.py')
    parser.add_argument('forms', type=Path, help='output of the example second_opinion')
    parser.add_argument('--draft', default='incoai')
    parser.add_argument('--write', type=Path, help='new folder with a record for each form')
    parser.add_argument('--arm', type=json.loads, default={'draft': 'incoai', 'rows': 'free'},
                        help='the other fields of the arms that --write adds')
    args = parser.parse_args()
    record = json.loads((args.record / 'record.json').read_text())
    names = [text['name'] for text in record['texts']]
    texts = [Text(args.record, text['name'], text['first'], args.draft) for text in record['texts']]
    base = []
    for text in texts:
        _, _, draft, target = text.places(0)
        base.append(kept(target, softmax(draft)))
    print(f'draft alone: {np.mean(base):.1%} kept')
    for folder in sorted(path for path in args.forms.iterdir() if path.is_dir()):
        forms = [np.fromfile(folder / f'{name}.scores.f32', '<f4').reshape(-1, CANDIDATES).astype(float) for name in names]
        if any(len(scores) != len(text.ids) for scores, text in zip(forms, texts)):
            raise ValueError(f'{folder.name} has other starts than the record')
        found = judge(texts, forms)
        shares = ' '.join(f'{100 * gain:+.2f}({share:.0%})' for share, gain in found['spread'])
        print(f"{folder.name:32} {100 * np.mean(found['gains']):+.2f} points, by text",
              ' '.join(f'{100 * gain:+.2f}' for gain in found['gains']),
              '| weights', ' '.join(f'{weight:.2f}' for weight in found['weights']), '| by sureness', shares, flush=True)
        if folder.name == 'whole':
            experts = [np.fromfile(folder / f'{name}.experts.u32', '<u4') for name in names]
            print('  uses on the 16, 32, 64, 128 most used experts:', ' '.join(f'{share:.0%}' for share in concentration(experts)))
        if args.write:
            write(args.record, args.write / folder.name, names, texts, forms, found['weights'], args.arm)


if __name__ == '__main__':
    main()

"""Summarize a replay of the speculation loop: every arm against the first one.

The replay (compute/examples/replay.rs) prints a line of JSON for every arm and
text. See qwen4-replay.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np

RESAMPLES = 2000


def label(arm):
    return arm.get('name') or json.dumps(arm, sort_keys=True)


def summary(lines, seed=0):
    """For each arm, the figures of every text and of all of them, and the time saved against the first arm.

    The interval resamples blocks of text, the same ones for both arms.
    """
    arms = {}
    for line in lines:
        arms.setdefault(label(line['arm']), {})[line['text']] = line
    first = next(iter(arms.values()))
    texts = list(first)
    if any(list(found) != texts for found in arms.values()):
        raise ValueError('the arms have different texts')

    def cost(found, names):
        """(tokens, milliseconds) of every block."""
        return np.concatenate([np.array(found[name]['blocks'])[:, :2] for name in names])

    def rate(blocks):
        """Tokens per millisecond."""
        return blocks[..., 0].sum(axis=-1) / blocks[..., 1].sum(axis=-1)

    report = {}
    for name, found in arms.items():
        rows = {}
        for title, names in [('all', texts), *((text, [text]) for text in texts)]:
            blocks = np.concatenate([np.array(found[text]['blocks']) for text in names])
            tokens, time, cycles = blocks.sum(axis=0)
            sizes = np.sum([found[text]['sizes'] for text in names], axis=0)
            own, base = cost(found, names), cost(first, names)
            drawn = np.random.default_rng(seed).integers(0, len(own), (RESAMPLES, len(own)))
            gains = rate(own[drawn]) / rate(base[drawn]) - 1
            rows[title] = {
                'tokens_per_cycle': tokens / cycles, 'rows_per_cycle': sum(found[text]['rows'] for text in names) / cycles,
                'ms_per_token': time / tokens, 'tokens_per_second': 1000 * tokens / time,
                'drafts': sum(found[text]['drafts'] for text in names) / cycles,
                'sizes': (sizes / sizes.sum()).tolist(),
                'gain': rate(own) / rate(base) - 1, 'interval': np.percentile(gains, [2.5, 97.5]).tolist(),
            }
        report[name] = rows
    return report


def table(report):
    texts = [text for text in next(iter(report.values())) if text != 'all']
    lines = ['| Arm | Tokens per cycle | Rows per cycle | One row | Draft runs | ms per token | Speed against the first | '
             + ' | '.join(texts) + ' |', '| ---' + ' | ---:' * (6 + len(texts)) + ' |']
    for name, rows in report.items():
        row = rows['all']
        low, high = row['interval']
        cells = [name, f"{row['tokens_per_cycle']:.3f}", f"{row['rows_per_cycle']:.2f}", f"{row['sizes'][1]:.0%}",
                 f"{row['drafts']:.0%}", f"{row['ms_per_token']:.3f}", f"{row['gain']:+.2%} ({low:+.2%} to {high:+.2%})",
                 *(f"{rows[text]['gain']:+.1%}" for text in texts)]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path, help='the lines that the replay printed')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    report = summary([json.loads(line) for line in args.replay.read_text().splitlines()])
    print(json.dumps(report, indent=1) if args.json else table(report))


if __name__ == '__main__':
    main()

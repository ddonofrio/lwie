"""Decides whether `router_rounded` gains in whole prompts (issue #240).

    python router.py RESULTS

RESULTS holds `router-N.accepted`, each with the name of the table of an accepted
process of `plain_step prompt`. The rule, fixed before the run: at 4,000 or at 32,000
tokens the first token comes sooner in every process, and the mean gain is larger than the
largest distance between the two equal arms, `best` and `again`. A gain at one length alone
counts, for that length. Anything less is no clear gain. `router.verdict` then holds `gain` or `none`, and measure.sh reads it.
"""
import sys
from pathlib import Path
from statistics import mean

LENGTHS, PROCESSES = (4000, 32000), 4


def read(path):
    """The mean first token of each length and arm over the visits of a process."""
    lines = [line.split('\t') for line in path.read_text().splitlines() if line and not line.startswith('#')]
    header, rows = lines[0], lines[1:]
    at = [header.index(name) for name in ('tokens', 'arm', 'first token ms')]
    times = {}
    for row in rows:
        length, arm, first = (row[place] for place in at)
        times.setdefault((int(length), arm), []).append(float(first))
    return {key: mean(values) for key, values in times.items()}


def main(results):
    results = Path(results)
    named = sorted(results.glob('router-*.accepted'))
    assert len(named) == PROCESSES, f'{len(named)} accepted processes, and the rule needs {PROCESSES}'
    tables = [read(results / path.read_text().strip()) for path in named]
    clear = []
    print('tokens\tprocess\tbest ms\tagain ms\trouter_rounded ms\tgain ms\tequal arms ms')
    for length in LENGTHS:
        gains, noise = [], []
        for number, table in enumerate(tables, 1):
            best, again, rounded = (table[length, arm] for arm in ('best', 'again', 'best+router_rounded'))
            gains.append((best + again) / 2 - rounded)
            noise.append(abs(best - again))
            print(length, number, *(f'{value:.1f}' for value in (best, again, rounded, gains[-1], noise[-1])), sep='\t')
        clear.append(min(gains) > 0 and mean(gains) > max(noise))
        print(f'# {length} tokens: mean gain {mean(gains):.1f} ms, equal arms up to {max(noise):.1f} ms apart, {"gain" if clear[-1] else "no clear gain"}')
    verdict = 'gain' if any(clear) else 'none'
    (results / 'router.verdict').write_text(verdict + '\n')
    print(f'# router_rounded: {verdict}')


if __name__ == '__main__':
    main(*sys.argv[1:])

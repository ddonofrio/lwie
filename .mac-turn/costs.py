"""Puts the times of `verify_pass rows` into `Costs::MEASURED`: costs.py ROWS.tsv PACE.rs

A size gets the mean of its trees, the way up and the way down. What a row takes
beside a sibling or without one stays, because those differences come from the
experts that rows share.
"""
import re
import sys


def main(rows, pace):
    times = {}
    for line in open(rows):
        fields = line.rstrip('\n').split('\t')
        if fields[0] == 'tree' and fields[2] in ('up', 'down'):
            times.setdefault(int(fields[1]), []).append(float(fields[3]))
    if sorted(times) != list(range(1, 17)) or any(len(two) != 2 for two in times.values()):
        sys.exit(f'{rows} lacks times: {({size: len(two) for size, two in times.items()})}')
    means = [round(sum(times[size]) / 2, 1) for size in range(1, 17)]
    # A larger pass never costs less, or the choice of rows would ask for more on its own.
    for index in range(1, 16):
        means[index] = max(means[index], means[index - 1])
    text = open(pace).read()
    new, count = re.subn(r'(MEASURED: Self = Self \{\n\s+pass: \[)[^\]]*', lambda found: found[1] + ', '.join(map(str, means)), text)
    assert count == 1, 'the table is not where it was'
    open(pace, 'w').write(new)
    print('pass:', means)


main(*sys.argv[1:])

"""Turn the profiled replies of the Qwen4 program `speculate` into the tables of
modules/apple-m5-pro/qwen4/cycle-profile.md, beside Splash's figures."""
import argparse
import json
from statistics import mean, median

from splash_profile import covered, union

WARM_CYCLES = 64
SIZES = (1, 2, 4, 8, 16)
# What the host does while it waits for the device. Its other parts are work.
AWAITS = {'await draft': 'draft', 'await pass': 'pass'}
# Splash's parts of modules/apple-m5-pro/qwen4/splash-profile.md, each dispatch alone,
# in ms with 8 rows and with one. The engines cut their work at different places, so
# only these sums hold the same work, but for the shared expert: Splash counts its
# products with the dense ones, and LWIE with the experts.
DETAILED = 'Dense products and stream mixes'
STAGES = {
    DETAILED: (('Mixes', 'RecurrentProducts', 'AttentionProducts'), (7.30 + 0.61, 6.61 + 0.53)),
    'Experts': (('Experts',), (15.38 + 2.94 + 1.39 + 0.24, 10.29 + 3.46 + 1.33 + 0.19)),
    'Recurrent step': (('Recurrent',), (0.68, 0.60)),
    'Attention and its index': (('Attention',), (0.31 + 0.06, 0.28 + 0.04)),
    'N-gram, embedding and row copies': (('Embedding', 'Ngram'), (0.09, 0.06)),
    'Draft': (('Draft',), (1.77, None)),
    'Head, selection and commit': (('Head', 'Commit'), (1.75, 1.52)),
}


def gaps(work, start, end):
    """The parts of [start, end] outside disjoint, sorted spans."""
    out = []
    for a, b in work:
        if a > start:
            out.append((start, min(a, end)))
        start = max(start, b)
    if end > start:
        out.append((start, end))
    return [(a, b) for a, b in out if b > a]


def split(cycle):
    """The time of a cycle without a command on the device, in ms, by its reason.

    The host is always in one part of the cycle. A gap while it only waits is the way
    of a command to the device, or of the news of its end back, unless the host was
    serving an expert then."""
    work = union(cycle['draft'] + cycle['pass'])
    served = union(cycle['served'])
    reasons = {}

    def add(name, time):
        if time > 0:
            reasons[name] = reasons.get(name, 0.0) + time

    idle = gaps(work, 0.0, cycle['time'])
    for start, end in idle:
        add('experts', covered(served, start, end))
        for a, b in gaps(served, start, end):
            for doing, *span in cycle['host']:
                low, high = max(a, span[0]), min(b, span[1])
                if high <= low:
                    continue
                if doing not in AWAITS:
                    add(doing, high - low)
                    continue
                own = cycle[AWAITS[doing]]
                first, last = min(c[0] for c in own), max(c[1] for c in own)
                add('command start' if high <= first else 'command end' if low >= last else 'between commands', high - low)
    return sum(b - a for a, b in idle), reasons


def host(cycle):
    """The host's own work in ms, by its part. The fetch and the experts run beside the device."""
    parts = {}
    for doing, start, end in cycle['host']:
        if doing not in AWAITS and doing not in ('caller', 'fetch'):
            parts[doing] = parts.get(doing, 0.0) + end - start
    parts['fetch'] = cycle['fetch']
    parts['serve experts'] = sum(end - start for start, end in cycle['served'])
    return parts


def read(texts):
    """The profiled replies, each with the replays of its cycles."""
    replies = {}
    for text in texts:
        own = {}
        for line in filter(None, text.splitlines()):
            value = json.loads(line)
            key = value['prompt'], value['visit'], value['arm']
            if value.get('timeline'):
                own[key] = {'cycles': value['timeline'], 'replays': []}
            elif 'replays' in value:
                own[key]['replays'] = value['replays']
        for key, reply in own.items():
            replies.setdefault(key[::2], []).append(reply)
    if not replies:
        raise ValueError('No reply has a profile. Put a `p` behind the arm')
    return replies


def waits(replies):
    """For each cycle that ran again: its rows, its missing experts, how much longer the
    device had commands in the reply than with every expert in memory, and how long the
    host served experts.

    The replay also finds the weights, the caches and the slots just used, and no SSD
    read beside it. The cycles that missed nothing show what that alone saves."""
    found = []
    for reply in replies:
        for line in reply['replays']:
            cycle, run = reply['cycles'][line['cycle']], line['runs'][-1]
            if cycle['lost'] or run['fused']['missing'] or run['again']['missing']:
                continue
            ran = sum(b - a for a, b in union(cycle['pass']))
            longer = ran - (run['fused']['device'] + run['again']['device']) / 2
            found.append((cycle, longer, sum(b - a for a, b in cycle['served'])))
    return found


def launch(replies, skip=WARM_CYCLES):
    """The figures of a cycle as the reply ran it: means, but for the named medians."""
    counted = [cycle for reply in replies for cycle in reply['cycles'][skip:]]
    # A pass that ran twice would show the device's work in the first as time without a command.
    cycles = [cycle for cycle in counted if not cycle['lost']]
    if not cycles:
        raise ValueError(f'No reply has more than {skip} cycles')
    lost = [cycle['time'] for cycle in counted if cycle['lost']]
    idle = []
    reasons, work = {}, {}
    for cycle in cycles:
        time, own = split(cycle)
        idle.append(time)
        for found, sums in ((own, reasons), (host(cycle), work)):
            for name, value in found.items():
                sums[name] = sums.get(name, 0.0) + value / len(cycles)
    again = waits(replies)
    inside = [longer for _, longer, _ in again]
    waited = [(split(cycle)[0] + longer, cycle['time']) for cycle, longer, _ in again]
    return {
        'cycles': len(cycles), 'lost': len(lost), 'lost_mean': mean(lost) if lost else None, 'cycle': median(c['time'] for c in cycles), 'cycle_mean': mean(c['time'] for c in cycles),
        'rows': mean(c['rows'] for c in cycles), 'tokens': mean(c['kept'] for c in cycles),
        'missing': mean(c['missing'] for c in cycles), 'idle': mean(idle), 'reasons': reasons, 'host': work,
        'replayed': len(inside), 'inside': mean(inside) if inside else None,
        'without_work': median(w for w, _ in waited) if waited else None,
        'without_work_mean': mean(w for w, _ in waited) if waited else None,
        'share': sum(w for w, _ in waited) / sum(t for _, t in waited) if waited else None,
    }


def by_rows(replies):
    """The means of `waits` by the rows of the pass, without and with missing experts."""
    groups = {}
    for cycle, longer, served in waits(replies):
        size = next((size for size in SIZES if cycle['rows'] <= size), SIZES[-1])
        groups.setdefault(size, ([], []))[cycle['missing'] > 0].append((longer, served))
    out = {}
    for size, (none, some) in sorted(groups.items()):
        out[size] = {
            'resident': len(none), 'control': mean(longer for longer, _ in none) if none else None,
            'missing': len(some), 'wait': mean(longer for longer, _ in some) if some else None,
            'served': mean(served for _, served in some) if some else None,
        }
    return out


def stages(replies):
    """For each number of rows, the median ms of a pass and of each of its parts alone."""
    found = {}
    for reply in replies:
        for line in reply['replays']:
            for run in line['runs']:
                if any(run[name]['missing'] for name in ('fused', 'again', 'apart')) or not run['parts']:
                    continue
                own = found.setdefault(run['rows'], {'noise': [], 'pass': [], 'parts': []})
                own['pass'].append((run['fused']['device'] + run['again']['device']) / 2)
                own['noise'].append(run['fused']['device'] - run['again']['device'])
                own['parts'].append({**run['parts'], 'Draft': line['draft'], 'Commit': line['commit']})
    out = {}
    for rows, own in sorted(found.items()):
        names = sorted({name for parts in own['parts'] for name in parts})
        unknown = set(names) - {name for parts, _ in STAGES.values() for name in parts}
        if unknown:
            raise ValueError(f'No stage has the parts {sorted(unknown)}')
        out[rows] = {
            'passes': len(own['pass']), 'pass': median(own['pass']), 'noise': median(own['noise']),
            'alone': median(sum(time for name, time in parts.items() if name not in ('Draft', 'Commit')) for parts in own['parts']),
            'parts': {name: median(parts.get(name, 0.0) for parts in own['parts']) for name in names},
        }
    return out


def ms(value):
    return '' if value is None else f'{value:.2f}'


def table(head, rows):
    lines = ['| ' + ' | '.join(head) + ' |', '| --- |' + ' ---: |' * (len(head) - 1)]
    return '\n'.join(lines + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]) + '\n'


def report(replies, skip=WARM_CYCLES):
    out = []
    launches = {f'{prompt}, {arm}': launch(own, skip) for (prompt, arm), own in sorted(replies.items())}
    out.append('### Cycles\n\n' + table(
        ('Prompt and arm', 'Cycles', 'Lost cycles', 'Mean of a lost one', 'Cycle', 'Verify rows', 'Tokens per cycle', 'Missing experts', 'Without work, median', 'Without work, mean', 'Share of the cycle'),
        [(name, r['cycles'], r['lost'], ms(r['lost_mean']), ms(r['cycle']), f"{r['rows']:.1f}", ms(r['tokens']), f"{r['missing']:.1f}", ms(r['without_work']),
          ms(r['without_work_mean']), '' if r['share'] is None else f"{r['share']:.1%}") for name, r in launches.items()]))
    names = sorted({name for r in launches.values() for name in r['reasons']}, key=lambda n: -max(r['reasons'].get(n, 0) for r in launches.values()))
    out.append('### Why the device has no work, mean ms of a cycle\n\n' + table(
        ('Prompt and arm', 'Inside a pass, for experts', 'Without a command', *names),
        [(name, ms(r['inside']), ms(r['idle']), *(ms(r['reasons'].get(n, 0.0)) for n in names)) for name, r in launches.items()]))
    lines = []
    for (prompt, arm), own in sorted(replies.items()):
        for size, r in by_rows(own).items():
            lines.append((f'{prompt}, {arm}', size, r['resident'], ms(r['control']), r['missing'], ms(r['wait']), ms(r['served'])))
    out.append('### The wait inside a pass and its control, mean ms\n\n' + table(
        ('Prompt and arm', 'Rows, up to', 'Passes without a miss', 'Longer than their replay', 'Passes with one', 'Longer than their replay', 'The host served for'), lines))
    names = sorted({name for r in launches.values() for name in r['host']}, key=lambda n: -max(r['host'].get(n, 0) for r in launches.values()))
    out.append("### The host's work, mean ms of a cycle\n\n" + table(
        ('Prompt and arm', *names), [(name, *(f"{r['host'].get(n, 0.0):.3f}" for n in names)) for name, r in launches.items()]))

    # The wide replies have every size over the same cycles. Others only fill in without them.
    wide = [reply for (_, arm), own in replies.items() if 'w' in arm for reply in own]
    found = stages(wide or [reply for own in replies.values() for reply in own])
    sizes = [rows for rows in found if rows in SIZES]
    lines = []
    for stage, (parts, (eight, one)) in STAGES.items():
        lines.append((stage, *(ms(sum(found[rows]['parts'].get(part, 0.0) for part in parts)) for rows in sizes), ms(one), ms(eight)))
        if stage == DETAILED:
            lines.extend((f'· {part}', *(ms(found[rows]['parts'].get(part, 0.0)) for rows in sizes), '', '') for part in parts)
    lines.append(('**Pass as it runs, experts in memory**', *(ms(found[rows]['pass']) for rows in sizes), '', ''))
    lines.append(('Its parts alone, together', *(ms(found[rows]['alone']) for rows in sizes), '', ''))
    lines.append(('Difference of two equal runs', *(f"{found[rows]['noise']:+.3f}" for rows in sizes), '', ''))
    lines.append(('Passes', *(found[rows]['passes'] for rows in sizes), '', ''))
    if sizes:
        out.append('### Stages by rows, each part alone, median ms\n\n' + table(
            ('Stage', *(f'{rows} rows' if rows > 1 else '1 row' for rows in sizes), 'Splash, 1 row', 'Splash, 8 rows'), lines))
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', help='output of `speculate` with a profiled arm, such as 1x4p or 1x4wp')
    parser.add_argument('--skip', type=int, default=WARM_CYCLES, help='cycles at the start of a reply that do not count')
    options = parser.parse_args()
    texts = []
    for path in options.files:
        with open(path, encoding='utf-8') as file:
            texts.append(file.read())
    print(report(read(texts), options.skip))


if __name__ == '__main__':
    main()

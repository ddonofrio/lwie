"""Prints what the JSON lines of the example `speculate` say: summary.py FILE..."""
import collections
import json
import statistics
import sys

NAMES = ['code', 'code-new', 'prose', 'prose-new']
SPLASH = {'code': 112.2, 'code-new': 113.1, 'prose': 101.7, 'prose-new': 104.3}

lines = [json.loads(line) for name in sys.argv[1:] for line in open(name)]
# A profile adds lines without a reply.
lines = [line for line in lines if 'cycles' in line]
groups = collections.defaultdict(list)
for line in lines:
    groups[line['arm'], line['prompt']].append(line)
# Splash's medians of issue 42, from another session. They are no paired comparison.
print('arm\tprompt\tvisits\ttokens/s\tSplash earlier\tms/cycle\ttokens/cycle\trows/cycle\tmissing/cycle')
for (arm, prompt), own in sorted(groups.items()):
    per = lambda key: sum(line[key] for line in own) / sum(line['cycles'] for line in own)
    rate = statistics.median(line['tokens_per_second'] for line in own)
    seconds = sum(line['seconds'] for line in own) / sum(line['cycles'] for line in own)
    name = NAMES[prompt]
    print(f'{arm}\t{name}\t{len(own)}\t{rate:.1f}\t{SPLASH[name]}\t{seconds * 1e3:.2f}\t{per("tokens"):.2f}\t{per("rows"):.2f}\t{per("missing_experts"):.2f}')

sizes = collections.defaultdict(list)
for line in lines:
    # The first cycle has no draft before it, and the last one starts none.
    for cycle in line['passes'][1:-1]:
        sizes[line['arm'], cycle['size'], len(cycle['parents'])].append(cycle['cycle_ms'])
print('\narm\tsize\trows\tcycles\tmedian ms')
for (arm, size, rows), times in sorted(sizes.items()):
    print(f'{arm}\t{size}\t{rows}\t{len(times)}\t{statistics.median(times):.2f}')

for line in lines:
    if not line.get('check'):
        continue
    check, control = line['check'], line['check']['control']
    print(f"\nprompt {line['prompt']}, {line['arm']}, registers {line['registers']}: {len(check['differing'])} of {line['tokens']} tokens differ, {len(control['differing'])} in the control")
    for name, found, key in [('reply', check['differing'], 'reply_score'), ('control', control['differing'], 'control_score')]:
        # A score that the plain step did not keep is below its best twenty.
        gaps = sorted(one['plain_score'] - one[key] if one[key] is not None else float('inf') for one in found)
        print(f'  gaps, {name}:', *(f'{gap:.3f}' for gap in gaps))
print(f"\nlargest footprint {max(line['footprint'] for line in lines) / 1e9:.2f} GB")

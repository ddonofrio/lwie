"""Arms of one run beside 1x4: ratio of the rates with 95% intervals. pairs.py FILE

The first visit of each text and arm is left out, because it reads more experts."""
import collections, json, math, statistics, sys
NAMES = ['code', 'prose', 'prose-new']
found = collections.defaultdict(list)
for line in map(json.loads, open(sys.argv[1])):
    if 'tokens_per_second' in line and line['visit'] > 0:
        found[line['arm'], line['prompt']].append(line)
arms = sorted({arm for arm, _ in found} - {'1x4'})
rate = lambda own: [math.log(line['tokens_per_second']) for line in own]
print('arm\ttext\tvisits\tmedian tokens/s\tratio to 1x4\t95%')
for arm in ['1x4'] + arms:
    change = error = 0
    for prompt, name in enumerate(NAMES):
        own, base = rate(found[arm, prompt]), rate(found['1x4', prompt])
        difference = statistics.mean(own) - statistics.mean(base)
        square = statistics.variance(own) / len(own) + statistics.variance(base) / len(base)
        change, error = change + difference / 3, error + square / 9
        low, high = (math.exp(difference + side * 1.96 * math.sqrt(square)) for side in (-1, 1))
        print(f'{arm}\t{name}\t{len(own)}\t{math.exp(statistics.median(own)):.1f}\t{math.exp(difference):.4f}\t{low:.4f} to {high:.4f}')
    low, high = (math.exp(change + side * 1.96 * math.sqrt(error)) for side in (-1, 1))
    print(f'{arm}\tall three\t\t\t{math.exp(change):.4f}\t{low:.4f} to {high:.4f}')

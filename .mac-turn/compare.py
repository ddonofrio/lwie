"""Pairs the replies of two arms by prompt and visit. Usage: compare.py FILE.jsonl ..."""
import json, math, random, statistics as st, sys

def interval(logs):
    draw = random.Random(1)
    means = sorted(st.fmean(draw.choices(logs, k=len(logs))) for _ in range(5000))
    return [100 * (math.exp(x) - 1) for x in (st.fmean(logs), means[125], means[4874])]

for path in sys.argv[1:]:
    lines = [json.loads(line) for line in open(path)]
    lines = [x for x in lines if "tokens_per_second" in x]
    arms = list(dict.fromkeys(x["arm"] for x in lines))
    by = {(x["arm"], x["prompt"], x["visit"]): x for x in lines}
    print(f"\n{path}: {len(lines)} replies")
    for arm in arms:
        own = [x for x in lines if x["arm"] == arm]
        cycles = sum(x["cycles"] for x in own)
        mean = lambda key: sum(x[key] * x["cycles"] for x in own) / cycles
        print(f"  {arm}: {sum(x['tokens'] for x in own) / sum(x['seconds'] for x in own):.1f} tokens/s, {1e3 * sum(x['seconds'] for x in own) / cycles:.3f} ms a cycle, "
              f"{sum(x['tokens'] for x in own) / cycles:.3f} tokens, {sum(x['rows'] for x in own) / cycles:.2f} rows, {sum(x['pass_rows'] for x in own) / cycles:.2f} run, "
              f"{sum(x['missing_experts'] for x in own) / cycles:.2f} missing, host {mean('processor_ms'):.2f} ms, handoffs "
              + "/".join(f"{sum(x['handoffs_ms'][i] * x['cycles'] for x in own) / cycles:.3f}" for i in (0, 1))
              + f", lost {sum(x['lost'] for x in own)}, misfits {sum(x['misfits'] for x in own)}, repeated {sum(x['repeated'] for x in own)}, footprint {max(x['footprint'] for x in own) / 1e9:.2f} GB")
    if len(arms) != 2: continue
    # The first visit brings the experts of a text into memory, for the arm that comes first.
    keys = [k[1:] for k in by if k[0] == arms[0] and (arms[1], *k[1:]) in by and k[2] > 0]
    for name, value in (("tokens a second", lambda x: x["tokens_per_second"]), ("time of a cycle", lambda x: x["seconds"] / x["cycles"]), ("tokens a cycle", lambda x: x["tokens"] / x["cycles"]), ("energy of a token", lambda x: x["joules"] / x["tokens"])):
        logs = [math.log(value(by[(arms[1], *k)]) / value(by[(arms[0], *k)])) for k in keys]
        mid, low, high = interval(logs)
        parts = [f"{100 * (math.exp(st.fmean(l for k, l in zip(keys, logs) if k[0] == p)) - 1):+.2f}" for p in sorted({k[0] for k in keys})]
        print(f"  {arms[1]} against {arms[0]}, {name}: {mid:+.2f}% ({low:+.2f} to {high:+.2f}, {len(keys)} pairs), by prompt {' '.join(parts)}")
    print(f"  equal replies: {sum(by[(arms[0], *k)]['reply'] == by[(arms[1], *k)]['reply'] for k in keys)} of {len(keys)}")

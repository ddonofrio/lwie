"""Each arm of `plain_step prompt` against the mean of `best` and `again` of the same visit. forms.py FILE"""
import statistics
import sys

rows = {}
for line in open(sys.argv[1], encoding="utf-8"):
    part = line.rstrip("\n").split("\t")
    if len(part) > 5 and part[0].isdigit():
        rows.setdefault(int(part[0]), {}).setdefault(part[2], {})[int(part[1])] = float(part[3])
for tokens, arms in rows.items():
    base = {visit: statistics.mean((arms["best"][visit], arms["again"][visit])) for visit in arms["best"]}
    noise = max(abs(arms["best"][visit] / arms["again"][visit] - 1) for visit in base)
    print(f"{tokens} tokens: best {statistics.median(arms['best'].values()):.1f} ms, best and again differ by {noise:.2%} at most in one visit")
    for arm, own in arms.items():
        gaps = [own[visit] / base[visit] - 1 for visit in sorted(own)]
        clear = "slower" if min(gaps) > 0 else "faster" if max(gaps) < 0 else "unresolved"
        if arm in ("best", "again") or abs(statistics.mean(gaps)) <= noise:
            clear = "inside the noise"
        print(f"  {arm:24} {statistics.median(own.values()):9.1f} ms  {statistics.mean(gaps):+7.2%}  {' '.join(f'{gap:+.2%}' for gap in gaps)}  {clear}")

"""The new prices beside the old ones, by length: pairs.py OUT

Leaves out refused processes and the first visit of each arm to a text, which reads the
prompt or brings its experts."""
import collections, json, math, statistics, sys
from pathlib import Path

NAMES, NEW, OLD = ["code-rust", "code-1", "prose-1"], "1x4+3", "1x4+3o"
out, found, cycles = Path(sys.argv[1]), collections.defaultdict(list), collections.defaultdict(list)
for file in sorted(out.glob("*.verdict.json")):
    label = file.name.removesuffix(".verdict.json")
    accepted = json.loads(file.read_text())["accepted"]
    print("#", label, "accepted" if accepted else "refused, left out")
    if label.startswith("lengths") or not accepted:
        continue
    for reply in map(json.loads, (out / f"{label}.out").read_text().splitlines()):
        if reply["visit"] == 0:
            continue
        length = "1,000, 6,614 slots" if label.startswith("small") else ["4,000", "32,000", "97,000"][reply["prompt"] // 3]
        key = length, NAMES[reply["prompt"] % 3], reply["arm"]
        found[key].append(math.log(reply["tokens_per_second"]))
        cycles[key] += [len(one["parents"]) if "parents" in one else one["rows"] for one in reply["passes"]]
print("tokens\ttext\treplies\tnew, tokens/s\told\tratio\t95%\trows a pass, new\told")
row = lambda *cells: print(*cells, sep="\t")
for length in dict.fromkeys(length for length, *_ in found):
    change = error = 0
    for name in NAMES:
        new, old = found[length, name, NEW], found[length, name, OLD]
        difference = statistics.mean(new) - statistics.mean(old)
        square = statistics.variance(new) / len(new) + statistics.variance(old) / len(old)
        change, error = change + difference / 3, error + square / 9
        low, high = (math.exp(difference + side * 1.96 * math.sqrt(square)) for side in (-1, 1))
        rows = [statistics.mean(cycles[length, name, arm]) for arm in (NEW, OLD)]
        row(length, name, len(new), *(f"{math.exp(statistics.median(one)):.1f}" for one in (new, old)), f"{math.exp(difference):.4f}", f"{low:.4f} to {high:.4f}", *(f"{one:.2f}" for one in rows))
    low, high = (math.exp(change + side * 1.96 * math.sqrt(error)) for side in (-1, 1))
    row(length, "all three", "", "", "", f"{math.exp(change):.4f}", f"{low:.4f} to {high:.4f}")

"""How many cycles ran at each number of rows, for issue 220: rows.py OUT

By length, text and arm, and apart for the replies in which some guess was copied: the
records count copies by reply, not by cycle. Every reply counts, also the first visit and
those of refused processes, since these are counts and not times."""
import collections, json, sys
from pathlib import Path

NAMES = ["code-rust", "code-1", "prose-1"]
cycles, sizes, replies, copied, matched = (collections.defaultdict(collections.Counter) for _ in range(5))
for file in sorted(Path(sys.argv[1]).glob("*.out")):
    if file.stem.startswith("lengths"):
        continue
    for reply in map(json.loads, file.read_text().splitlines()):
        length = "1,000, 6,614 slots" if file.stem.startswith("small") else ["4,000", "32,000", "97,000"][reply["prompt"] // 3]
        for name in (NAMES[reply["prompt"] % 3], "all three"):
            key = length, name, reply["arm"], "with copies" if reply["copied"] else "none copied"
            replies[key]["all"] += 1
            copied[key]["all"] += reply["copied"]
            matched[key]["all"] += reply["matches"]
            cycles[key].update(len(one["parents"]) for one in reply["passes"])
            sizes[key].update(one["size"] for one in reply["passes"])
print("tokens\ttext\tarm\tcopies\treplies\tcopied rows\tmatches\tcycles\t9 to 16 rows, %\t" + "\t".join(map(str, range(1, 17))) + "\tcycles by encoded size")
for key in sorted(cycles):
    count = cycles[key]
    total = sum(count.values())
    large = sum(number for rows, number in count.items() if rows > 8)
    print(*key, replies[key]["all"], copied[key]["all"], matched[key]["all"], total, f"{100 * large / total:.2f}", *(count[rows] for rows in range(1, 17)), dict(sorted(sizes[key].items())), sep="\t")

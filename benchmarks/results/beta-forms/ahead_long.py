"""#107: each arm of `ported-long` or `ported-third` against the engine without rooms in the same round, by part of the reply.

    ahead_long.py STEP [FOLDER]"""
import glob
import json
import os
import statistics as st
import sys

step, folder = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__)) + "/raw"
runs = {}
for path in sorted(glob.glob(f"{folder}/{step}-pair-*.txt")):
    if json.load(open(path[:-4] + ".verdict.json")).get("accepted"):
        name = os.path.basename(path)[:-4].removesuffix("-again").rsplit("-", 2)
        runs[tuple(name)] = [json.loads(line) for line in open(path) if line.startswith("{")]


def parts(reply):
    """Milliseconds of the prompt with the first 256 tokens, and of the rest."""
    made, early = 0, reply["prompt_seconds"] * 1e3
    for step in reply["passes"]:
        if made >= 256:
            break
        made, early = made + len(step["kept"]), early + step["cycle_ms"]
    whole = (reply["prompt_seconds"] + reply["seconds"]) * 1e3  # `seconds` begins after the prompt
    return early, whole - early, whole


found, texts = {}, 0
for (pair, arm, store), replies in runs.items():
    plain = runs.get((pair, "none", store))
    if arm == "none" or not plain:
        continue
    for index, (one, other) in enumerate(zip(replies, plain)):
        texts += one["reply"] != other["reply"]
        ours, theirs = parts(one), parts(other)
        found.setdefault((store, index + 1, arm), []).append([(a - b, b) for a, b in zip(ours, theirs)])
print("processes", len(runs), "replies that differ", texts)
for key, pairs in sorted(found.items()):
    print(*key, "pairs", len(pairs), *(f"| {what} {st.median(p[n][0] for p in pairs):+.1f} ms of {st.median(p[n][1] for p in pairs):.0f}, "
          f"sooner {sum(p[n][0] < 0 for p in pairs)}" for n, what in enumerate(("prompt and 256 tokens", "rest", "all"))))

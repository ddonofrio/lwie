"""#107: each arm of `ahead-start` against the engine without rooms in the same round and store, by reply and part of it.

    ahead_start.py [FOLDER [STEP]]    STEP is ahead-start, ahead-control1024 or ahead-control4096. An arm named one256 reads ahead one guess in the first 256 tokens, two256 two guesses"""
import glob
import json
import os
import statistics as st
import sys

folder = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)) + "/raw"
step = sys.argv[2] if len(sys.argv) > 2 else "ahead-start"
runs = {}
for path in sorted(glob.glob(f"{folder}/{step}-three-*.txt")):
    verdict = path[:-4] + ".verdict.json"
    if os.path.exists(verdict) and json.load(open(verdict)).get("accepted"):
        name = os.path.basename(path)[:-4].removesuffix("-again").rsplit("-", 2)
        runs[tuple(name)] = [json.loads(line) for line in open(path) if line.startswith("{")]


def parts(reply, limit):
    """Milliseconds of the prompt, of the tokens up to `limit`, of those after it, and of all."""
    made, early, prompt = 0, 0, reply["prompt_seconds"] * 1e3
    for step in reply["passes"]:
        if made >= limit:
            break
        made, early = made + len(step["kept"]), early + step["cycle_ms"]
    seconds = reply["seconds"] * 1e3  # it begins after the prompt
    return prompt, early, seconds - early, prompt + seconds


found, texts, rooms, whole = {}, 0, 0, {}
for (text, arm, store), replies in runs.items():
    plain = runs.get((text, "none", store))
    if arm == "none" or not plain:
        continue
    total = 0
    for index, (one, other) in enumerate(zip(replies, plain)):
        texts += one["reply"] != other["reply"]
        rooms += one["ahead"]["rooms_at_end"] != 0
        ours, theirs = parts(one, int(arm.lstrip("abcdefghijklmnopqrstuvwxyz"))), parts(other, int(arm.lstrip("abcdefghijklmnopqrstuvwxyz")))
        found.setdefault((store, index + 1, arm), []).append([(a - b, b) for a, b in zip(ours, theirs)])
        total += ours[3] - theirs[3]
    whole.setdefault((store, arm), []).append(total)
print("processes", len(runs), "replies that differ", texts, "replies that end with rooms", rooms)
for key, pairs in sorted(found.items()):
    print(*key, "pairs", len(pairs), *(f"| {what} {st.median(p[n][0] for p in pairs):+.1f} of {st.median(p[n][1] for p in pairs):.0f} ms, "
          f"sooner {sum(p[n][0] < 0 for p in pairs)}" for n, what in enumerate(("prompt", "up to the limit", "after it", "all"))))
for key, totals in sorted(whole.items()):
    print("THREE REPLIES", *key, f"median {st.median(totals):+.1f} ms, mean {st.mean(totals):+.1f}, sooner {sum(t < 0 for t in totals)} of {len(totals)}", [round(t, 1) for t in sorted(totals)])

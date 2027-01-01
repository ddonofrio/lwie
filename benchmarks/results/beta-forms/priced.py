"""Issue 327: ordinary requests with a head, whose loop prices its drafts, before and after the price follows the reader.

    priced.py PROTOCOL run NAME=WORK...       each WORK is a folder that battery.py built. Two rounds, turned
    priced.py PROTOCOL compare NAME=WORK...   seconds after the first token, equal tokens, passes by the tokens they gave, wired memory"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import battery  # noqa: E402
from cases import DEFAULT, FOUND  # noqa: E402

works = {name: Path(path).resolve() for name, path in (one.split("=") for one in sys.argv[3:])}
cases = [FOUND[name] for name in ("sweep-code-10000-x1", "sweep-code-50000-x1", "sweep-code-100000-x1",
                                  "text-prose-10000-x1", "text-conversation-10000-x1")]
ROUNDS = (1, 2, 3, 4)
if sys.argv[2] == "run":
    for turn in ROUNDS:
        for case in cases:
            for work in list(works.values())[::1 if turn % 2 else -1]:
                battery.measure(work, [(turn, case, DEFAULT)])
else:
    for case in cases:
        replies, base = {}, None
        for name, work in works.items():
            seconds, firsts, held, passes = [], [], [], Counter()
            for turn in ROUNDS:
                for folder in sorted((work / "runs").glob(f"{turn}-{case.name}-{DEFAULT}-[0-9]")):
                    found = battery.observe(work, folder)
                    if not found["accepted"]:
                        continue
                    visit = json.loads((folder / "stdout.jsonl").read_text().splitlines()[0])
                    request = visit["requests"][0]
                    seconds.append((request["last_token_ns"] - request["first_token_ns"]) / 1e9)
                    firsts.append((request["first_token_ns"] - request["arrival_ns"]) / 1e9)
                    held.append(found["visits"][0]["reply_peak"] / 2**30)
                    replies.setdefault(name, []).append(visit["outputs"][0]["ids"])
                    times = request["token_times_ns"]
                    # Tokens of one pass come out together, so a gap of 2 ms or more divides two passes.
                    starts = [0, *(i for i in range(1, len(times)) if times[i] - times[i - 1] > 2e6), len(times)]
                    passes = Counter(b - a for a, b in zip(starts, starts[1:]))
            middle = statistics.median(seconds)
            base = base or middle
            print("PRICED", case.name, name, "seconds", [round(s, 3) for s in seconds], f"median {middle:.3f} ({100 * (middle / base - 1):+.2f}%)",
                  f"first {statistics.median(firsts):.3f} wired {max(held):.2f} GiB passes {sum(passes.values())} by tokens {sorted(passes.items())}")
        known = [ids for own in replies.values() for ids in own]
        print("PRICED", case.name, "replies equal", all(ids == known[0] for ids in known), len(known))

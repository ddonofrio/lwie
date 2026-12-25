"""Time to the first text of both engines, by prompt length. summary.py OUT"""
import json
import statistics
import sys
from pathlib import Path

rows, own = {}, {}
bad = 0
for line in (Path(sys.argv[1]) / "visits.jsonl").open(encoding="utf-8"):
    visit = json.loads(line)
    if visit["round"] in ("warm-up", "check"):
        continue
    if visit["error"] or "cached prompt tokens" in visit["problems"] or "ttft_s" not in visit:
        bad += 1
        continue
    text, length = visit["prompt"].rsplit("-", 1)
    assert visit["usage"]["prompt_tokens"] == int(length), visit["usage"]
    rows.setdefault((int(length), visit["engine"]), {}).setdefault(text, []).append((visit["round"], visit["ttft_s"] * 1e3))
    # What LWIE says its prompt took, with the first step and the rows that its draft reads.
    if visit["engine"] == "lwie" and visit["result"].get("prompt_ms"):
        own.setdefault(int(length), []).append(visit["result"]["prompt_ms"])
print(f"{bad} visits left out")
print("tokens\tengine\tvisits\tmedian ms\tleast\tmost\tmedian of each round\tmedian of each text")
for (length, engine), texts in sorted(rows.items()):
    every = [time for times in texts.values() for _, time in times]
    # In the first round of a process the store has not seen the texts.
    rounds = [f"{statistics.median(time for times in texts.values() for own_round, time in times if own_round == number):.1f}"
              for number in sorted({number for times in texts.values() for number, _ in times})]
    print(length, engine, len(every), f"{statistics.median(every):.1f}", f"{min(every):.1f}", f"{max(every):.1f}", " ".join(rounds),
          ", ".join(f"{text} {statistics.median(time for _, time in times):.1f}" for text, times in sorted(texts.items())), sep="\t")
for length, times in sorted(own.items()):
    print(f"LWIE says prompt_ms {statistics.median(times):.1f} at {length} tokens")

"""First token of the three arms: medians of the processes, and differences with what a start right after Splash adds taken out."""
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

from tools.versus_report import T

ARMS = {"splash": "Splash", "lwie": "LWIE", "lwie-joined": "LWIE, state_joined (off by default)"}
PROMPTS = {"code-4k": "4,000", "code-32k": "32,000", "code-100k": "100,000"}


def arm(process):
    return re.search(r"-(lwie-joined|lwie|splash)-\d+(?:~\d+)?$", process)[1]


def fit(rows):
    """Least squares over processes: one time for each arm, and one addition for a start right after Splash."""
    x = np.array([[*(row["arm"] == name for name in ARMS), row["after"] == "splash"] for row in rows], float)
    y = np.array([row["s"] for row in rows])
    present = x.any(axis=0)
    x = x[:, present]
    free = len(y) - np.linalg.matrix_rank(x)
    if np.linalg.matrix_rank(x) < x.shape[1] or free < 1:
        return None
    found = np.linalg.lstsq(x, y, rcond=None)[0]
    cover = np.linalg.inv(x.T @ x) * (((y - x @ found) ** 2).sum() / free)

    def of(weights):
        weights = np.array(weights, float)
        if weights[~present].any():
            return None  # It needs an arm that did not run
        weights = weights[present]
        reach = T[min(free, len(T)) - 1] * (weights @ cover @ weights) ** 0.5
        return weights @ found, weights @ found - reach, weights @ found + reach
    return of


def main(folder):
    folder = Path(folder)
    def read(name):
        return [json.loads(line) for line in (folder / name).open(encoding="utf-8")]
    events = read("processes.jsonl")
    ends = [row for row in events if row["event"] == "end"]
    for row in events:
        if row["event"] == "failed":
            print("Failed:", row["process"], row["reason"])
    # What ran before a process, whether or not it came to its end
    starts = [row["process"] for row in events if row["event"] == "start"]
    before = {name: arm(starts[place - 1]) if place else None for place, name in enumerate(starts)}
    visits, left = {}, []
    for row in read("visits.jsonl"):
        if row["prompt"] not in PROMPTS or not isinstance(row["round"], int) or row["stage"] == "discarded":
            continue
        problems = [problem for problem in row["problems"] if "output tokens" not in problem]
        if problems or row["process"] not in {end["process"] for end in ends}:
            left.append((row["process"], row["prompt"], problems))
            continue
        visits.setdefault(row["prompt"], {}).setdefault(row["process"], []).append(row["ttft_s"])
    print("| Tokens | Arm | Processes | Visits | First token, s: median (lowest to highest process) |\n| --- | --- | --- | --- | --- |")
    for prompt, name in PROMPTS.items():
        for key, title in ARMS.items():
            own = [group for process, group in visits.get(prompt, {}).items() if arm(process) == key]
            middles = [statistics.median(group) for group in own]
            if own:
                print(f"| {name} | {title} | {len(own)} | {sum(map(len, own))} | {statistics.median(middles):.3f} ({min(middles):.3f} to {max(middles):.3f}) |")
    print("\nWhere LWIE's first token goes, medians of the visits in s. The engine's own time is `prompt_ms`, inside the first token:\n")
    print("| Tokens | Arm | First token | Engine reads the prompt | Makes the state | The rest |\n| --- | --- | --- | --- | --- | --- |")
    for prompt, name in PROMPTS.items():
        for key, title in ARMS.items():
            own = [(row["ttft_s"], row["result"]["prompt_ms"] / 1e3, row["result"]["session_ms"] / 1e3) for row in read("visits.jsonl")
                   if row["prompt"] == prompt and row["stage"] != "discarded" and arm(row["process"]) == key and "prompt_ms" in row["result"] and row.get("ttft_s")]
            if own:
                parts = [*zip(*own), [first - engine - state for first, engine, state in own]]
                print(f"| {name} | {title} | " + " | ".join(f"{statistics.median(part):.3f}" for part in parts) + " |")
    print("\n| Tokens | Difference | s, 95% interval | Share |\n| --- | --- | --- | --- |")
    for prompt, name in PROMPTS.items():
        of = fit([{"arm": arm(process), "after": before[process], "s": statistics.median(group)} for process, group in visits.get(prompt, {}).items()])
        if of is None:
            print(f"| {name} | too few processes | | |")
            continue
        for title, weights, base in (("LWIE less Splash", (-1, 1, 0, 0), (1, 0, 0, 0)), ("state_joined less Splash", (-1, 0, 1, 0), (1, 0, 0, 0)),
                                     ("state_joined less LWIE", (0, -1, 1, 0), (0, 1, 0, 0)), ("A start right after Splash", (0, 0, 0, 1), (1, 0, 0, 0))):
            if of(weights) is None:
                continue
            value, low, high = of(weights)
            print(f"| {name} | {title} | {value:+.3f} ({low:+.3f} to {high:+.3f}) | {value / of(base)[0]:+.1%} |")
    print("\nProcess by process, first token in s:")
    for process in starts:
        print(process, "after", before[process], *(f"{prompt} " + " ".join(f"{s:.3f}" for s in visits[prompt][process]) for prompt in PROMPTS if process in visits.get(prompt, {})))
    long = [row for row in read("visits.jsonl") if row["prompt"] in PROMPTS]
    bodies = [json.loads(row["request_body"])["messages"][0]["content"] for row in long]
    print(f"\nLong visits: {len(bodies)}, different texts among them: {len(set(bodies))}")
    for prompt in PROMPTS:
        print(prompt, "tokens:", sorted({(row.get("usage") or {}).get("prompt_tokens") for row in long if row["prompt"] == prompt}, key=str))
    print("\nLeft out:", left or "nothing")
    gaps = [later["wall"] - row["wall"] for row, later in zip(ends, [event for event in events if event["event"] == "start"][1:])]
    print(f"Rest between processes: {min(gaps):.0f} to {max(gaps):.0f} s")
    print("Swap, MB:", *(round(row["swap_after_bytes"] / 1e6) for row in ends))
    free = [row["before"]["free_disk_bytes"] / 2**30 for row in ends]
    print(f"Free disk before each process: {min(free):.2f} to {max(free):.2f} GiB. Splash's slots:", sorted({row["started"]["slots"] for row in ends if row["engine"] == "splash"}))
    for key, title in ARMS.items():
        peaks = [row["peak_footprint_bytes"] or 0 for row in read("visits.jsonl") if arm(row["process"]) == key]
        if peaks:
            print(f"Peak memory, {title}: {max(peaks) / 1e9:.2f} GB")


if __name__ == "__main__":
    main(sys.argv[1])

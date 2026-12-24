"""Compare the routes to one engine: its own program, the SDK and HTTP.

Each route continues the same sequences of token IDs with the same seed and
prints a JSON line for each reply. The IDs have to be equal.

  http SEQUENCES COUNT SEED [--base URL]   continue them through a running lwied
  compare CONTROL ROUTE [ROUTE ...]        IDs and rates of files of such lines
"""
import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STOPS = (248044, 248046)  # A program can give the stop token, a server does not


def read_stream(lines, clock):
    """The IDs of a streamed completion, with the times of the first and the last."""
    ids, times, reason = [], [], None
    for line in lines:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(event["error"])
        if "lwie_token_id" in event:
            ids.append(event["lwie_token_id"])
            times.append(clock())
        for choice in event.get("choices", []):
            reason = choice.get("finish_reason") or reason
    return ids, times, reason


def http(args):
    with OPENER.open(args.base + "/v1/models", timeout=60) as reply:
        model = json.load(reply)["data"][0]["id"]
    for index, line in enumerate(Path(args.sequences).read_text().splitlines()):
        body = {"model": model, "prompt": [int(word) for word in line.split()], "max_tokens": args.count, "seed": args.seed, "stream": True, "lwie_details": True}
        request = urllib.request.Request(args.base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        start = time.perf_counter()
        with OPENER.open(request, timeout=1800) as reply:
            ids, times, reason = read_stream(reply, time.perf_counter)
        first, last = (times[0], times[-1]) if times else (start, start)
        print(json.dumps({"route": "http", "prompt": index, "reply": ids, "first_seconds": first - start, "seconds": last - first, "finish_reason": reason}), flush=True)


def replies(path):
    """The lines of a file by prompt. Several visits to a prompt have the same IDs."""
    found = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["reply"] and row["reply"][-1] in STOPS:
            row["reply"].pop()
        found.setdefault(row["prompt"], []).append(row)
    return found


def rate(rows):
    return statistics.median((len(row["reply"]) - 1) / row["seconds"] if row["seconds"] else 0 for row in rows)


def first_difference(one, other):
    same = next((at for at, pair in enumerate(zip(one, other)) if pair[0] != pair[1]), min(len(one), len(other)))
    return None if len(one) == len(other) == same else same


def compare(args):
    control, equal = replies(args.control), True
    for path in args.routes:
        route = replies(path)
        if route.keys() != control.keys():
            raise SystemExit(f"{path} has other prompts than {args.control}")
        for prompt, rows in sorted(route.items()):
            wanted = control[prompt][0]["reply"]
            places = [first_difference(wanted, row["reply"]) for row in control[prompt] + rows]
            place = min((at for at in places if at is not None), default=None)
            equal = equal and place is None
            verdict = "equal" if place is None else f"differs at token {place}"
            own, base = rate(rows), rate(control[prompt])
            print(f"{path} prompt {prompt}: {verdict}, {len(wanted)} tokens, {own:.2f} tokens/s against {base:.2f} ({own / base - 1 if base else 0:+.2%})")
    if not equal:
        raise SystemExit("The routes give other tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("http")
    one.add_argument("sequences")
    one.add_argument("count", type=int)
    one.add_argument("seed", type=int)
    one.add_argument("--base", default="http://127.0.0.1:8080")
    one.set_defaults(action=http)
    one = commands.add_parser("compare")
    one.add_argument("control")
    one.add_argument("routes", nargs="+")
    one.set_defaults(action=compare)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()

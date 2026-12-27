"""Measure a running Splash or lwied server through its Chat Completions interface.

One request at a time, each with its own cache_salt, so the prefix cache serves
none of it. lwied ignores the salt, and a visit that finds cached tokens there is
marked too. Every visit is kept as one JSON line, a failed one included. macOS
only: footprints come from proc_pid_rusage.

  prompts OUT --source DIR [DIR ...]      write the frozen prompts
      --lengths N [N ...] --keep FILE     add lengths to the prompts of FILE
  run OUT --prompts FILE --process NAME   measure and append visits
      --base URL --pid PID                of an lwied, which has no /status
  summary FILE [FILE ...]                 medians, spread and run count
"""
import argparse
import ctypes
import json
import math
import re
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:8123"
NOISE_BUDGET = 0.4  # tokens/s: one fifth of the 2 tokens/s to resolve
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
SHORT = {
    "code": "Write a Python function that parses an ISO 8601 date string without using any libraries, with type hints and unit tests.",
    "prose": "Write a short story about a lighthouse keeper who finds a letter washed ashore after a storm.",
    "code-new": "Write a Go function that merges overlapping time intervals, with a table-driven test.",
    "prose-new": "Explain to a curious teenager why the sky is dark at night even though there are so many stars.",
}
TASK = "\n```\n\nExplain what this code does, module by module, and list the mistakes you find in it."


def call(path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as reply:
        return json.load(reply)


# Reduction


def read_stream(lines, clock):
    seen = {"emissions": [], "text": "", "reasoning": "", "usage": {}, "timings": {}, "metrics": {}, "result": {}, "finish": None, "error": None}
    for line in lines:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        now = clock()
        event = json.loads(line[6:])
        if "error" in event:
            seen["error"] = event["error"]
            continue
        for field in ("usage", "timings", "metrics"):
            seen[field] = event.get(field) or seen[field]
        seen["result"] = event.get("lwie_result") or seen["result"]
        for choice in event.get("choices", []):
            part = choice.get("delta") or {}
            thought = part.get("reasoning_content") or part.get("reasoning") or ""
            answer = part.get("content") or ""
            seen["finish"] = choice.get("finish_reason") or seen["finish"]
            if thought or answer:
                seen["emissions"].append([now, len(thought) + len(answer)])
                seen["reasoning"] += thought
                seen["text"] += answer
    return seen


def endpoints(start, first, last, end, tokens):
    return {
        "ttft_s": (first - start) / 1e9,
        "tok_s": (tokens - 1) / ((last - first) / 1e9) if last > first else None,
        "request_s": (end - start) / 1e9,
    }


def problems(visit, limit, splash=True):
    """What keeps a visit from counting. A second turn (series T) may find the first one in a cache."""
    found = []
    if visit["error"]:
        return ["error"]
    usage, count = visit["usage"], visit["usage"].get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    shared = (visit["metrics"].get("cache") or {}).get("deduplicated_tokens")
    # lwied reports its cached tokens in the usage alone.
    if visit.get("series") != "T" and (cached != 0 or splash and (visit["timings"].get("cache_n"), shared) != (0, 0)):
        found.append("cached prompt tokens")
    if count != limit:
        found.append(f"{count} output tokens")
    return found


def run_count(deviation):
    return max(8, math.ceil((2 * deviation / NOISE_BUDGET) ** 2))


def rotated(cells, number):
    cut = number % len(cells)
    return cells[cut:] + cells[:cut]


# The machine


class Usage(ctypes.Structure):
    """struct rusage_info_v4 of <sys/resource.h>."""

    NAMES = """user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size
    phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time
    child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime diskio_bytesread
    diskio_byteswritten qos_default qos_maintenance qos_background qos_utility qos_legacy
    qos_user_initiated qos_user_interactive billed_system_time serviced_system_time logical_writes
    lifetime_max_phys_footprint instructions cycles billed_energy serviced_energy
    interval_max_phys_footprint runnable_time""".split()
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in NAMES]


def usage(pid):
    info = Usage()
    if ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(info)):
        return None
    return {name: getattr(info, name) for name in Usage.NAMES}


def tree(pid):
    found = [pid]
    for parent in found:
        out = subprocess.run(["pgrep", "-P", str(parent)], capture_output=True, text=True).stdout
        found += [int(child) for child in out.split()]
    return found


def sampled(mode, number):
    """Whether a round samples inside its visits. Alternation runs on, off, off, on, which balances drift."""
    if mode == "alternate":
        return number == "warm-up" or number % 4 in (0, 3)
    return mode == "on"


def shell(command):
    return subprocess.run(command, shell=True, capture_output=True, text=True).stdout.strip()


def wired():
    """The wired bytes of the whole Mac. All memory that a GPU command uses is wired, whichever engine holds it."""
    text = shell("vm_stat")
    page, pages = re.search(r"page size of (\d+) bytes", text), re.search(r"Pages wired down:\s+(\d+)", text)
    return int(page[1]) * int(pages[1]) if page and pages else None


def display_asleep():
    graphics = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    return bool(graphics.CGDisplayIsAsleep(graphics.CGMainDisplayID()))


def host(pids, splash=True):
    return {
        "monotonic_ns": time.monotonic_ns(),
        "wall": time.time(),
        "status": call("/status") if splash else None,
        "processes": {str(pid): usage(pid) for pid in pids},
        "vm_stat": shell("vm_stat"),
        "swapusage": shell("sysctl -n vm.swapusage"),
        "pressure_level": shell("sysctl -n kern.memorystatus_vm_pressure_level"),
        "memory_free": shell("memory_pressure | tail -1"),
        "thermal": shell("pmset -g therm"),
        "power": shell("pmset -g batt | head -1"),
        "load": shell("sysctl -n vm.loadavg"),
        "display_asleep": display_asleep(),
        "busiest": shell("ps -axo pid,%cpu,comm -r | head -6"),
    }


class Sampler(threading.Thread):
    """Footprints ten times a second, and swap and wired memory once a second. Splash gives Metal and K/V bytes too."""

    def __init__(self, pids, splash=True):
        super().__init__(daemon=True)
        self.splash = splash
        self.pids, self.rows, self.slow, self.done = pids, [], [], threading.Event()

    def run(self):
        turn = 0
        while not self.done.is_set():
            footprints = [(usage(pid) or {}).get("phys_footprint") for pid in self.pids]
            self.rows.append([time.monotonic_ns(), *footprints])
            if turn % 10 == 0 and not self.splash:
                self.slow.append({"ns": time.monotonic_ns(), "swap": shell("sysctl -n vm.swapusage"), "wired": wired()})
            elif turn % 10 == 0:
                try:
                    status = call("/status", timeout=5)
                    self.slow.append(
                        {
                            "ns": time.monotonic_ns(),
                            "metal": status["memory_actual"],
                            "kv_allocated": status["kv"]["allocated_bytes"],
                            "charged": status["memory_governor"]["charged_bytes"],
                            "pressure": status["memory_pressure"],
                            "thermal": status["thermal_state"],
                            "swap": shell("sysctl -n vm.swapusage"),
                            "wired": wired(),
                        }
                    )
                except (OSError, ValueError, KeyError) as error:
                    self.slow.append({"ns": time.monotonic_ns(), "error": repr(error)})
            turn += 1
            self.done.wait(0.1)


def second_turn(record, request):
    """What a client sends to go on from a visit: its messages, the whole reply and one more request."""
    sent = json.loads(record["request_body"])
    reply = {"role": "assistant", "content": record["text"], "reasoning_content": record["reasoning"]}
    return {"messages": [*sent["messages"], reply, {"role": "user", "content": request}], "cache_salt": sent["cache_salt"]}


def visit(model, pids, series, name, prompt, limit, sampling=True, splash=True, details=True):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": uuid.uuid4().hex,
    }
    if series not in ("L", "E"):
        body["temperature"] = 0
    if series.startswith("E"):  # A text to write again with a change, and nothing before it
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if series == "S":
        body["seed"] = 1  # LWIE then repeats a reply, whatever its store holds
    if not splash and details:
        body["lwie_details"] = True  # Its result then has the seed, the cycles and the passes
    if isinstance(prompt, dict):
        body |= prompt
    sent = json.dumps(body)
    record = {"series": series, "prompt": name, "limit": limit, "cache_salt": body["cache_salt"], "request_body": sent, "sampler": sampling, "details": details, "before": host(pids, splash)}
    request = urllib.request.Request(BASE + "/v1/chat/completions", sent.encode(), {"Content-Type": "application/json"})
    sampler = Sampler(pids, splash) if sampling else None
    if sampler:
        sampler.start()
    seen = read_stream([], time.monotonic_ns)
    start = time.monotonic_ns()
    try:
        with OPENER.open(request, timeout=1800) as reply:
            seen = read_stream(reply, time.monotonic_ns)
    except OSError as error:
        seen["error"] = repr(error) + (error.read().decode() if hasattr(error, "read") else "")
    end = time.monotonic_ns()
    if sampler:
        sampler.done.set()
        sampler.join()
    rows, slow = (sampler.rows, sampler.slow) if sampler else ([], [])
    record.update(seen, start_ns=start, end_ns=end, pids=pids, footprints=rows, slow=slow, after=host(pids, splash))
    record["problems"] = problems(record, limit, splash)
    if seen["emissions"] and not seen["error"]:
        times = [at for at, _ in seen["emissions"]]
        record.update(endpoints(start, times[0], times[-1], end, seen["usage"]["completion_tokens"]))
    totals = [sum(value or 0 for value in row[1:]) for row in rows]
    record["peak_footprint_bytes"] = max(totals, default=None)
    record["peak_metal_bytes"] = max((row["metal"]["current_bytes"] for row in slow if "metal" in row), default=None)
    return record


# Commands


def write_prompts(args):
    files = sorted(path for source in args.source for path in Path(source).rglob("*.rs"))
    code = "Read this code.\n\n```rust\n" + "\n".join(path.read_text(encoding="utf-8") for path in files)
    model = call("/v1/models")["data"][0]["id"]

    def count(cut):
        body = {"model": model, "messages": [{"role": "user", "content": code[:cut] + TASK}]}
        return call("/v1/chat/completions/count_tokens", body)["input_tokens"]

    prompts = json.loads(Path(args.keep).read_text(encoding="utf-8")) if args.keep else dict(SHORT)
    for name, prompt in prompts.items():
        if prompt.endswith(TASK) and not code.startswith(prompt.removesuffix(TASK)):
            raise SystemExit(f"{name} comes from another source, so the lengths would not hold the same text")
    for target in args.lengths:
        if f"code-{target // 1000}k" in prompts:
            raise SystemExit(f"{args.keep} already has {target} tokens")
        low, high = 0, len(code)
        if count(high) < target:
            raise SystemExit(f"the source holds {count(high)} tokens, under {target}")
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if count(middle) <= target else (low, middle)
        cut = next((c for c in range(low, max(low - 400, 0), -1) if count(c) == target), None)
        if cut is None:
            raise SystemExit(f"no cut gives {target} tokens")
        prompts[f"code-{target // 1000}k"] = code[:cut] + TASK
    Path(args.out).write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")


def order(cells, rounds, first=0, rotate=True, warm_up=True):
    """The visits of a process as (round, series, prompt)."""
    plan = [("warm-up", *cells[0])] if warm_up else []
    for number in range(first, first + rounds):
        plan += [(number, *cell) for cell in (rotated(cells, number) if rotate else cells)]
    return plan


def measure(out, plan, prompts, process, pids, tokens, sampler="on", pause=1, splash=True, details="on", **own):
    """Make the visits of a plan and append each to the open file `out`. Returns them."""
    model, records = call("/v1/models")["data"][0]["id"], []
    for number, series, name in plan:
        record = visit(model, pids, series, name, prompts[name], tokens, sampled(sampler, number), splash, sampled(details, number))
        record.update(own, process=process, round=number)
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
        records.append(record)
        timings = record["timings"]
        print(
            process, number, series, name,
            f"{record.get('tok_s') or 0:.2f} tok/s, server {timings.get('predicted_per_second', 0):.2f},",
            f"first {record.get('ttft_s', 0):.3f} s, draft {timings.get('draft_n_accepted')}/{timings.get('draft_n')},",
            f"sampler {'on' if record['sampler'] else 'off'}, footprint {(record['peak_footprint_bytes'] or 0) / 1e9:.2f} GB, metal {(record['peak_metal_bytes'] or 0) / 1e9:.2f} GB,",
            record["finish"], *record["problems"], flush=True,
        )
        time.sleep(pause)
    return records


def run(args):
    global BASE
    BASE = args.base
    splash = args.pid is None
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    pids = tree(call("/status")["instance"]["pid"] if splash else args.pid)
    cells = [tuple(cell.split(":")) for cell in args.cells.split(",")]
    plan = order(cells, args.rounds, args.first_round, args.rotate, args.warm_up)
    with Path(args.out).open("a", encoding="utf-8") as out:
        measure(out, plan, prompts, args.process, pids, args.tokens, args.sampler, args.pause, splash, args.details)


def summary(args):
    cells = {}
    for path in args.files:
        for line in Path(path).open(encoding="utf-8"):
            row = json.loads(line)
            if row["round"] != "warm-up" and row.get("tok_s"):
                cells.setdefault((row["series"], row["prompt"], row.get("sampler", True), row.get("details", True)), {}).setdefault(row["process"], []).append(row)
    for (series, name, sampling, details), processes in sorted(cells.items()):
        for process, rows in [*processes.items(), ("all", [r for rows in processes.values() for r in rows])]:
            rates = [row["tok_s"] for row in rows]
            spread = statistics.stdev(rates) if len(rates) > 1 else 0
            shares = [r["timings"]["draft_n_accepted"] / r["timings"]["draft_n"] for r in rows if r["timings"].get("draft_n")]
            print(
                f"{series} {name:10} {'' if sampling else 'unsampled '}{'' if details else 'no details '}{process:10} visits {len(rates):3}  median {statistics.median(rates):7.2f}",
                f"range {min(rates):7.2f} to {max(rates):7.2f}  sd {spread:5.2f}  n {run_count(spread):5}",
                f"server {statistics.median(r['timings'].get('predicted_per_second', 0) for r in rows):7.2f}",
                f"first {statistics.median(r['ttft_s'] for r in rows):7.3f} s  accepted {statistics.median(shares or [0]):.3f}",
                f"distinct texts {len({r['reasoning'] + r['text'] for r in rows})}",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("prompts")
    one.add_argument("out")
    one.add_argument("--source", nargs="+", required=True)
    one.add_argument("--lengths", type=int, nargs="+", default=[32_000, 100_000], help="input tokens of the long prompts, in thousands")
    one.add_argument("--keep", help="frozen prompts that stay as they are")
    one.set_defaults(action=write_prompts)
    one = commands.add_parser("run")
    one.add_argument("out")
    one.add_argument("--prompts", required=True)
    one.add_argument("--process", required=True)
    one.add_argument("--base", default=BASE)
    one.add_argument("--pid", type=int, help="process of an lwied")
    one.add_argument("--cells", default=",".join(f"{series}:{name}" for name in SHORT for series in "LG"))
    one.add_argument("--rounds", type=int, default=8)
    one.add_argument("--first-round", type=int, default=0)
    one.add_argument("--rotate", action=argparse.BooleanOptionalAction, default=True)
    one.add_argument("--warm-up", action=argparse.BooleanOptionalAction, default=True)
    one.add_argument("--sampler", choices=("on", "off", "alternate"), default="on", help="read footprints and /status during the visit")
    one.add_argument("--details", choices=("on", "off", "alternate"), default="on", help="ask an lwied for lwie_result")
    one.add_argument("--tokens", type=int, default=1024)
    one.add_argument("--pause", type=float, default=1)
    one.set_defaults(action=run)
    one = commands.add_parser("summary")
    one.add_argument("files", nargs="+")
    one.set_defaults(action=summary)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()

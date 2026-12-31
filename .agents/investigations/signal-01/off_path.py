"""Time requests that ask for no token scores, on two builds, and compare their replies.

  off_path.py OUT MODEL CONTROL CANDIDATE

CONTROL and CANDIDATE are the `target/release` folders of the two builds, each with the
`replay` example and the Qwen3.5 module. The same folder twice gives the noise of the method.
Read `device-runbook.md` beside this file and `benchmarks/steady.md`. The records go to OUT.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
from tools import steady  # noqa: E402

ORDER = "ABBABAAB"
TRIES = 3
TEXTS = ROOT / "modules/apple-m5-pro/qwen3.5/compute/tests/fixtures"
SUFFIX = "dylib" if sys.platform == "darwin" else "so"


def requests():
    """Prompts of about 3,000 and 9,000 tokens, each greedy and sampled."""
    code = (TEXTS / "python_decode_3000.py").read_text(encoding="utf-8")
    prose = (TEXTS / "quijote_3000.txt").read_text(encoding="utf-8")
    prompts = [code, prose, prose + code + prose]
    settings = [{"temperature": 0.0}, {"seed": 7}]
    return [{"prompt": p, "overrides": {"max_tokens": 512, **s}} for p in prompts for s in settings]


def serve(folder, model, out):
    """One process: its records, each with the interval of its request in CLOCK_MONOTONIC.

    The end is when the line arrives, some milliseconds late. The verdict reads half seconds.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("LWIE_")}
    env["LWIE_MODULE_PATH"] = str(folder / f"liblwie_module_qwen35.{SUFFIX}")
    command = [folder / "examples/replay", model, out / "requests.json", out / "load.json"]
    records = []
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            end, record = time.clock_gettime_ns(time.CLOCK_MONOTONIC), json.loads(line)
            if "visit" in record:
                records.append({**record, "interval": [end - record["elapsed_ns"], end]})
    if child.returncode:
        raise SystemExit(f"{command[0]} ended with {child.returncode}")
    return records


def reply(record):
    """What has to be equal in both builds. No field of it is a time."""
    stats = record["stats"]
    drafts = {k: (stats.get("speculation") or {}).get(k) for k in ("head", "lookup")}
    return {"ids": record["ids"], "bytes": record["bytes"], "finish": stats["finish_reason"],
            "drafts": drafts, "metal_bytes": stats["device"]["metal_bytes"]}


def other(first, records):
    """Where a process parts from the first one: the visit, the request and the fields."""
    pairs = zip(first, records, strict=True)
    return [[r["visit"], r["request"], [k for k, v in reply(a).items() if v != reply(r)[k]]]
            for a, r in pairs if reply(a) != reply(r)]


def figures(records):
    """The second pass over the requests: the first holds the first long visit of the process."""
    again = [r["times_ns"] for r in records if r["visit"] == "reset"]
    tokens = sum(len(times) - 1 for times in again)
    return {
        "first_token_s": sum(times[0] for times in again) / 1e9,
        "tokens_per_s": tokens / sum(times[-1] - times[0] for times in again) * 1e9,
    }


def compare(runs):
    """Each figure of both arms. A difference inside the range of equal runs is unresolved."""
    found = {}
    for name in ("first_token_s", "tokens_per_s"):
        arms = {arm: [figure[name] for a, figure in runs if a == arm] for arm in "AB"}
        mean = {arm: statistics.mean(values) for arm, values in arms.items()}
        spread = {arm: (max(values) - min(values)) / mean[arm] for arm, values in arms.items()}
        change = mean["B"] / mean["A"] - 1
        noise = max(spread.values())
        found[name] = {
            "control": arms["A"], "candidate": arms["B"], "change_percent": 100 * change,
            "range_percent": {arm: 100 * value for arm, value in spread.items()},
            "resolved": abs(change) > noise,
        }
    return found


def main(out, model, control, candidate):
    out.mkdir(parents=True)
    (out / "requests.json").write_text(json.dumps(requests()))
    (out / "load.json").write_text("{}")
    folders, runs, refused, first, differ = {"A": control, "B": candidate}, [], {"A": 0, "B": 0}, None, {}
    with steady.Testbed(out) as bed:
        for place, arm in enumerate(ORDER, 1):
            for attempt in range(1, TRIES + 1):
                label = f"{place}-{arm}-{attempt}"
                bed.before(label)
                with bed.during(label) as run:
                    records = serve(folders[arm], model, out)
                (out / f"{label}.replies.json").write_text(json.dumps(records))
                first = first or records
                if parts := other(first, records):
                    differ[label] = parts
                verdict = run.verdict([r["interval"] for r in records if r["visit"] == "reset"])
                print(json.dumps({"run": label, "accepted": verdict["accepted"], "reasons": verdict["reasons"],
                                  "same_replies": not parts, **figures(records)}), flush=True)
                if verdict["accepted"]:
                    runs.append((arm, figures(records)))
                    break
                refused[arm] += 1
            else:
                raise SystemExit(f"Run {place} was refused {TRIES} times. This session gives no figure.")
    result = {"same_replies": not differ, "other_replies": differ, "refused": refused, **compare(runs)}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 1 if differ else 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    try:
        sys.exit(main(*(Path(word).resolve() for word in sys.argv[1:])))
    except steady.Refused as error:
        raise SystemExit(f"refused: {error}")

"""Generation of LWIE and Splash at about 100,000 and 129,000 tokens, in conversations that grow. See README.md.

A process reads one prompt of 100,000 tokens and goes on by turns, so that one reading gives several long replies.
    beside.py run OUT      eight processes, S L L S S L L S
    beside.py report OUT
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

from tools import splash, steady, versus

HOME = Path.home()
REPO = Path(os.environ.get("REPO", HOME / "code/lwie"))
FOLDER = Path(os.environ.get("SPLASH", HOME / "code/splash"))
ORDER = ["splash", "lwie", "lwie", "splash", "splash", "lwie", "lwie", "splash"]
TOKENS, ENOUGH = 1024, 512
# Of the 29,000 tokens between the two stored prompts, the part that takes the fifth prompt to about 125,700
PART = 21_500 / 29_000
GO_ON = "Go on with the next modules that you have not explained yet, one by one, in the same detail."  # A short answer would time too few tokens
PLAN = {"splash_slots": 6614, "free_disk_gib": 15}


def texts(prompts, number):
    """The first prompt of a process, and the message that makes its text longer. Each pair of processes has its own first line."""
    short, long, task = prompts["code-100k"], prompts["code-129k"], splash.TASK
    body = short.removesuffix(task)
    assert short.endswith(task) and long.startswith(body) and short.startswith("Read this code.")
    more = long.removesuffix(task)[len(body):]
    first = short.replace("Read this code.", f"Read this code, copy {number}.", 1)
    return first, "This is the rest of the code.\n\n" + more[: int(len(more) * PART)] + task


def visits(prompts, number, make):
    """Eight replies: four from 100,000 tokens on and four from about 125,700 on. `make` sends one prompt and returns its record."""
    first, more = texts(prompts, number)
    record = make(0, "100k", first)
    for turn in range(1, 8):
        record = make(turn, "100k" if turn < 4 else "129k", splash.second_turn(record, more if turn == 4 else GO_ON))


def run(out, args):
    out.mkdir(parents=True, exist_ok=True)
    args.out = out
    prompts = json.loads((HOME / "lwie-versus-trial/prompts.json").read_text())
    engines = {"splash": versus.Splash(args, PLAN), "lwie": versus.Lwie(args, PLAN, shipped=True)}
    bases = [engine.base for engine in engines.values()]
    log = (out / "processes.jsonl").open("a")
    with steady.Testbed(out / "testbed") as bed:
        for place, name in enumerate(ORDER):
            process, engine = f"{name}-{ORDER[:place].count(name) + 1}", engines[name]
            before, bed_state = versus.clear(PLAN, out, bases), bed.before(process)
            with bed.during(process) as held, (out / "visits.jsonl").open("a") as file:
                try:
                    pids, state = engine.start(out / f"{process}.log")

                    def make(turn, length, prompt):
                        record, = splash.measure(file, [(turn, "T", length)], {length: prompt}, process, pids, TOKENS, splash=name == "splash", details="off", engine=name)
                        if record["error"]:
                            raise versus.Refused(str(record["error"]))
                        verdict, usage = versus.judged(held, record), record["usage"]
                        with (out / "rates.jsonl").open("a") as rates:
                            rates.write(json.dumps({
                                "process": process, "engine": name, "turn": turn, "length": length, "tok_s": record.get("tok_s"), "ttft_s": record.get("ttft_s"),
                                "tokens": usage["completion_tokens"], "prompt": usage["prompt_tokens"], "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                                "footprint": record["peak_footprint_bytes"], "swap": record["after"]["swapusage"], **{key: verdict.get(key) for key in ("accepted", "reasons", "mhz", "gpu_c_max")},
                            }) + "\n")
                        return record

                    visits(prompts, place // 2 + 1, make)
                    log.write(json.dumps({"process": process, "identity": engine.identity(), "before": before, "bed": bed_state, "state": state, "ended": engine.report()}) + "\n")
                    log.flush()
                finally:
                    engine.stop()
            print(process, "ended", time.strftime("%H:%M:%S", time.gmtime()), flush=True)


def report(out):
    rows = [json.loads(line) for line in (out / "rates.jsonl").read_text().splitlines()]
    for row in rows:
        print(row["process"], row["turn"], row["prompt"], row["cached"], row["tokens"], f"{row['tok_s']:.1f} tok/s, first {row['ttft_s']:.2f} s, {row['footprint'] / 1e9:.2f} GB, {row['mhz'] or 0:.0f} MHz, {row['gpu_c_max']} C", "" if row["accepted"] else row["reasons"], row["swap"])
    for title, turns in (("the process's first reply left out", range(1, 8)), ("all replies", range(8))):
        for length in ("100k", "129k"):
            ends = {}
            for engine in ("splash", "lwie"):
                kept = [row for row in rows if row["engine"] == engine and row["length"] == length and row["turn"] in turns and row["accepted"] and row["tokens"] >= ENOUGH]
                medians = [statistics.median(row["tok_s"] for row in kept if row["process"] == process) for process in sorted({row["process"] for row in kept})]
                every = [row["tok_s"] for row in kept]
                ends[engine] = min(medians), max(medians)
                print(f"{title}, {length}, {engine}: median {statistics.median(every):.1f}, medians of {len(medians)} processes {min(medians):.1f} to {max(medians):.1f}, {len(every)} replies {min(every):.1f} to {max(every):.1f}")
            print("  LWIE is faster" if ends["lwie"][0] > ends["splash"][1] else "  Splash is faster" if ends["splash"][0] > ends["lwie"][1] else "  level: the ranges of the processes overlap")


if __name__ == "__main__":
    step, out = sys.argv[1], Path(sys.argv[2]).resolve()
    if step == "report":
        report(out)
    else:
        draft = REPO / ".build/qwen4-drafts-evidence/incoai"
        model = FOLDER / "models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        run(out, argparse.Namespace(splash=FOLDER, lwied=out.parent / "bin/lwied", module=out.parent / "bin/module.dylib", model=model, set=[f"draft={draft}"], port=8124, profiles=None))

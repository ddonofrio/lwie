"""Time the joint pass of LWIE without MTP at 3 to 8 requests, with long and short contexts. A diagnosis for PARALLEL-01.

The time of a pass is the generation span divided by its 1,023 passes. A step between two widths points at the
kernels of the wider pass, a constant slope per request at the work of each context, and the slope that remains with
short contexts at the products of the weights. Usage: widths.py WORK
"""

import fcntl
import sys
from pathlib import Path

from study import CANDIDATE, STUDIES
import conditions
from preflight import CONFIG, GEN
from run import room
from tools.metrics import require
from tools.runner import capture
from tools.validate import lines, read, utc, write


def main(work):
    experiment = read(work / "experiments" / STUDIES["scale"] / "experiment.json")
    engine = experiment["engines"][CANDIDATE]
    case = next(c for c in experiment["cases"] if c["concurrency"] == 8)
    source = work / "source/scale"
    short = work / "widths/inputs"
    short.mkdir(parents=True, exist_ok=True)
    for size in (10_000, 1_000):
        files = []
        for lane in case["lanes"]:
            path = source / lane["tokens"]["path"]
            if size < 10_000:
                ids = read(path)
                require(isinstance(ids, list), "A list of token IDs")
                path = short / f"{size}-{path.name}"
                write(path, ids[:size])
            files.append(str(path))
        for width in (4, 5, 8, 6, 7, 3):
            folder = work / "widths" / f"{size}-x{width}"
            if (folder / "record.json").exists():
                continue
            folder.mkdir(parents=True)
            write(folder / "job.json", dict(
                model=experiment["model"]["gguf"]["path"], input_files=files[:width],
                libraries=[p["path"] for p in engine["libraries"]], configuration=CONFIG, generation=GEN,
                options=engine["options"], explicit=False, decoding="greedy", concurrency=width,
                context_capacity=12_288, input_tokens=size, output_tokens=1024, mtp=False, draft_depth=0, draft_model=None))
            room(work, "scale", width)
            (work / "conditions/widths").mkdir(parents=True, exist_ok=True)
            with conditions.tool(work) as bed:
                bed.before(f"widths/{folder.name}")
                with bed.during(f"widths/{folder.name}") as run:
                    code = capture(engine["command"], folder, 900)
                rows = list(lines(folder / "stdout.jsonl"))
                require(code == 0 and len(rows) == 2, f"{folder.name} ended with {code}")
                spans, reasons = [], []
                for row in rows:
                    r = row["requests"]
                    # Every request may end early on its own text. Only full ones give the time of a pass of this width.
                    spans.append((max(q["last_token_ns"] for q in r) - max(q["first_token_ns"] for q in r)) / 1e6 / (min(q["actual_output"] for q in r) - 1))
                    reasons.append(run.verdict([(row["batch_start_ns"], row["batch_end_ns"])])["reasons"])
            outputs = [[q["actual_output"] for q in row["requests"]] for row in rows]
            write(folder / "record.json", dict(at=utc(), input_tokens=size, width=width, pass_ms=spans, outputs=outputs, reasons=reasons))
            print(utc(), folder.name, "ms per pass", *(f"{s:.2f}" for s in spans), "outputs", outputs[0], reasons, flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    with (folder / "experiments/.machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(folder)

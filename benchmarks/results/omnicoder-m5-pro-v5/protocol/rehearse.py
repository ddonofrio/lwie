"""A synthetic work folder in the format of the Mac, to exercise the offline path. Every output says so."""

import json
import sys
from pathlib import Path

from battery import inputs, job
from cases import DEFAULT, LONG, schedule
from tools.validate import read, write

SECOND = 10**9
SPEED = dict(llama=(300, 30), lwie=(500, 32))


def answer(work, case, arm, start, factor, part):
    """One line of an adapter for one visit."""
    engine = arm.split("-")[0]
    prompt, plain = SPEED[engine]
    mtp = arm.endswith("mtp")
    rate = plain * (3 if mtp or arm == DEFAULT else 1) * factor
    lanes = read(work / "lanes.json")
    source = "individual" if case.single else "pair" if case.group == "pair" else "scale"
    outputs = []
    for n in range(1, case.lanes + 1):
        path = lanes[f"{source}-{case.kind}-{case.tokens}-{n}"][1]
        reply = read(work / path) if path else dict(ids=list(range(1000, 2024)), bytes_hex="00")
        if part is not None:
            reply = dict(reply, ids=reply["ids"][:part] + [7] * (1024 - part))
        outputs.append(reply)
    first = start + int(case.lanes * case.tokens / prompt / factor * SECOND)
    last = first + int(1023 / rate * SECOND)
    steps = [dict(proposed=4, accepted=2, rejected=2, bonus=0, fallback=1)] * 341
    requests = [dict(request_id=f"r{k}", arrival_ns=start, prefill_start_ns=start + 1, prefill_end_ns=first - 1, first_token_ns=first, last_token_ns=last,
                     delivery_end_ns=last + 1, actual_input=case.tokens, actual_output=1024, cache_hits=0,
                     **(dict(mtp_steps=steps if case.single or engine == "llama" else []) if mtp else {})) for k in range(case.lanes)]
    return dict(batch_start_ns=start, batch_end_ns=last + 2, requests=requests, outputs=outputs,
                observed=dict(dispatch=dict(speculation="adaptive" if arm == DEFAULT else "off")))


def process(work, iteration, case, arm, attempt=1, hot=False):
    name = f"{iteration}-{case.name}-{arm}-{attempt}"
    folder = work / "runs" / name
    folder.mkdir(parents=True)
    parts = 770 if case.kind == "conversation" and arm.startswith("lwie") else None
    rows, start = [], 5 * SECOND
    for _ in range(case.visits(arm)):
        rows.append(answer(work, case, arm, start, 1 + 0.004 * iteration, parts))
        start = rows[-1]["batch_end_ns"] + SECOND
    (folder / "stdout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "stderr.txt").write_text("")
    write(folder / "job.json", {k: v for k, v in job(work, case, arm)[1].items() if k != "input_files"})
    write(folder / "host.json", [{}, {}])
    level = (12 + case.lanes * 0.2 + (0.3 if arm.startswith("llama") else 0)) * 2**30
    write(folder / "wired.json", dict(idle=[2**31, 5], rows=[[t, int(2**31 + level), 5] for t in range(0, start + SECOND, SECOND)]))
    write(folder / "record.json", dict(at="2026-01-01T00:00:00Z", round=iteration, case=case.name, arm=arm, attempt=attempt, rule=None))
    write(work / f"conditions/runs/{name}.before.json", dict(gpu_c=60.0, rpm=4900, busiest=[[1, 2.0, "program"]], engines="", disturbing=""))
    with (work / f"conditions/runs/{name}.samples.jsonl").open("w") as f:
        for t in range(0, start + 2 * SECOND, SECOND):
            f.write(json.dumps(dict(start_ns=t, end_ns=t + SECOND, mhz=1500 if hot else 1620, top_mhz=1620, busy=100, gpu_mw=1)) + "\n")
            f.write(json.dumps(dict(end_ns=t + SECOND, gpu_c=90, rpm=4895, rpm_max=4900, held=True, system_w=70)) + "\n")


def build(work):
    work.mkdir(parents=True)
    inputs(work)
    write(work / "builds.json", dict(version="0.0.0-rehearsal", commit="0" * 40, committed="2026-01-01T00:00:00Z", compiler="none", system="none",
                                     synthetic=True, files={"heads/head.gguf": "0" * 64}))
    plan = schedule()
    process(work, *plan[3], attempt=1, hot=True)
    for number, point in enumerate(plan):
        process(work, *point, attempt=2 if number == 3 else 1)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
    print("synthetic work folder with a prompt of", LONG)

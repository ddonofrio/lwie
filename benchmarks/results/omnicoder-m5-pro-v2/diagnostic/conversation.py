"""Unscored replay of the preserved 10K conversation parity failure."""

import sys
import time
from pathlib import Path
from uuid import uuid4

from tools.runner import capture, clock, identity, job, snapshot
from tools.validate import Bundle, checked, digest, lines, read, utc, write

work = Path(sys.argv[1])
mode = sys.argv[2]
assert mode in {"mtp-off", "mtp-on"}
bundle = Bundle(work / "experiments" / "m5-omnicoder-v2-short")
terminal = read(work / "short-complete.json")
ledger = bundle.root / "runs.jsonl"
assert terminal["ledger_sha256"] == digest(ledger)
trial = "case16-measure-1-2"
event = bundle.events[trial]
case = bundle.cases[event["case_id"]]
arm = bundle.m["engines"][event["engine"]]
rows = [row for row in lines(ledger) if row["trial_id"] == trial]
assert [(row["visit"], row["status"]) for row in rows] == [("first", "mismatch"), ("reset", "mismatch")]
original = bundle.directory(rows[0])
for artifact in ["job.json", "stdout.jsonl"]:
    assert digest(original / artifact) == rows[0]["evidence"][artifact]
audit = read(original / "job.json")
assert audit == job(bundle, event) and audit["mtp"] is True
lane = case["lanes"][0]
reference = checked(bundle.root, lane["reference"])
refs = [bundle.m["model"]["gguf"], arm["binary"], *arm["libraries"], arm["draft_model"]]
refs += [dict(lane[key], path=str(bundle.root / lane[key]["path"])) for key in ("tokens", "reference")]
for ref in refs:
    stamp = identity(ref)
    assert digest(Path(ref["path"])) == ref["sha256"] and identity(ref) == stamp
if mode == "mtp-off":
    audit.update(mtp=False, draft_depth=0, draft_model=None)
replay_id = str(uuid4())
folder = work / "replay" / f"conversation-10k-{mode}-{replay_id}"
folder.mkdir()
write(folder / "job.json", audit, "xb")
base = clock(), time.time_ns()
write(folder / "start.json", dict(
    replay_id=replay_id, at=utc(), mode=mode, scored=False,
    source_trial=trial, source_run_ids=[row["run_id"] for row in rows],
    source_manifest=bundle.sha, source_ledger_sha256=terminal["ledger_sha256"],
    source_job_sha256=digest(original / "job.json"),
    job_sha256=digest(folder / "job.json"), runner_sha256=digest(Path(__file__)),
    command=arm["command"], artifacts=refs, host=snapshot(base),
), "xb")
print(utc(), replay_id, mode, str(folder), flush=True)
code = capture(arm["command"], folder, bundle.p["timeout_s"])
write(folder / "after.json", snapshot(base), "xb")
print(utc(), replay_id, "exit", code, flush=True)

def difference(expected, actual):
    index = next((i for i in range(max(len(expected), len(actual)))
                  if expected[i : i + 1] != actual[i : i + 1]), None)
    if index is None:
        return None
    begin, end = max(0, index - 4), index + 5
    return dict(index=index, expected=list(expected[begin:end]), actual=list(actual[begin:end]))

scored = list(lines(original / "stdout.jsonl"))
replayed = list(lines(folder / "stdout.jsonl")) if code == 0 else []
summary = []
for record, prior in zip(replayed, scored, strict=True):
    assert record["visit"] == prior["visit"]
    assert record["mtp_enabled"] == (mode == "mtp-on")
    request = record["requests"][0]
    assert request["context_capacity"] == audit["context_capacity"]
    assert request["actual_input"] == audit["input_tokens"]
    assert record["observed"]["configuration"] == audit["configuration"]
    assert record["observed"]["options"] == audit["options"]
    actual = record["outputs"][0]
    earlier = prior["outputs"][0]
    summary.append(dict(
        visit=record["visit"], actual_tokens=request["actual_output"],
        against_reference_tokens=difference(reference["ids"], actual["ids"]),
        against_reference_bytes=difference(bytes.fromhex(reference["bytes_hex"]), bytes.fromhex(actual["bytes_hex"])),
        against_scored_mtp_tokens=difference(earlier["ids"], actual["ids"]),
        against_scored_mtp_bytes=difference(bytes.fromhex(earlier["bytes_hex"]), bytes.fromhex(actual["bytes_hex"])),
    ))
write(folder / "complete.json", dict(
    replay_id=replay_id, at=utc(), exit_code=code, comparisons=summary,
    artifacts={p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()},
), "xb")
assert code == 0 and len(summary) == 2
print(summary, flush=True)

"""Verify the archived unscored replay and its relationship to the scored attempt."""

import argparse
from pathlib import Path
from uuid import UUID

from tools.metrics import require
from tools.validate import Bundle, checked, digest, inside, lines, read

CHILD = "m5-omnicoder-v2-short"
TRIAL = "case16-measure-1-2"
VISITS = ["first", "reset"]
ARTIFACTS = {"after.json", "job.json", "rss.json", "start.json", "stderr.txt", "stdout.jsonl"}


def difference(expected, actual):
    for i in range(max(len(expected), len(actual))):
        if expected[i : i + 1] != actual[i : i + 1]:
            lo, hi = max(0, i - 4), i + 5
            return dict(index=i, expected=list(expected[lo:hi]), actual=list(actual[lo:hi]))
    return None


def comparisons(reference, replayed, scored):
    for records in (replayed, scored):
        require([r["visit"] for r in records] == VISITS, "Replay visit order")
    out = []
    for replay, original in zip(replayed, scored, strict=True):
        require(replay["mtp_enabled"] is False and original["mtp_enabled"] is True, "Replay mode")
        actual, earlier = (r["outputs"][0] for r in (replay, original))
        actual_bytes = bytes.fromhex(actual["bytes_hex"])
        n = replay["requests"][0]["actual_output"]
        require(n == len(actual["ids"]), "Replay output count")
        out.append(dict(
            visit=replay["visit"], actual_tokens=n,
            against_reference_tokens=difference(reference["ids"], actual["ids"]),
            against_reference_bytes=difference(bytes.fromhex(reference["bytes_hex"]), actual_bytes),
            against_scored_mtp_tokens=difference(earlier["ids"], actual["ids"]),
            against_scored_mtp_bytes=difference(bytes.fromhex(earlier["bytes_hex"]), actual_bytes),
        ))
    return out


def verify_files(folder, pins):
    for name, sha in pins.items():
        require(Path(name).name == name, "Local replay artifact name")
        require(digest(inside(folder, name)) == sha, f"Replay digest {name}")


def verify(work, runner=None):
    bundle = Bundle(work / "experiments" / CHILD)
    ledger = bundle.root / "runs.jsonl"
    terminal = read(work / "short-complete.json")
    ledger_sha = digest(ledger)
    require(terminal["ledger_sha256"] == ledger_sha, "Original short ledger digest")
    rows = [r for r in lines(ledger) if r["trial_id"] == TRIAL]
    require([(r["visit"], r["status"]) for r in rows] == [(v, "mismatch") for v in VISITS], "Original failure visits")
    original = bundle.directory(rows[0])
    verify_files(original, {key: rows[0]["evidence"][key] for key in ("job.json", "stdout.jsonl")})
    original_job = read(original / "job.json")
    event = bundle.events[TRIAL]
    arm = bundle.m["engines"][event["engine"]]
    lane = bundle.cases[event["case_id"]]["lanes"][0]
    checked(bundle.root, lane["tokens"])
    reference = checked(bundle.root, lane["reference"])
    scored = list(lines(original / "stdout.jsonl"))
    folders = sorted((work / "replay").glob("conversation-10k-mtp-off-*"))
    require(bool(folders), "Unscored replay evidence")
    receipts = []
    for folder in folders:
        start = read(inside(folder, "start.json"))
        end = read(inside(folder, "complete.json"))
        replay_id = str(UUID(start["replay_id"]))
        require(
            folder.name == f"conversation-10k-mtp-off-{replay_id}"
            and start["mode"] == "mtp-off" and start["scored"] is False
            and start["source_trial"] == TRIAL
            and start["source_manifest"] == bundle.sha
            and start["source_ledger_sha256"] == ledger_sha
            and start["source_run_ids"] == [r["run_id"] for r in rows]
            and start["source_job_sha256"] == digest(original / "job.json")
            and end["replay_id"] == replay_id and end["exit_code"] == 0
            and set(end["artifacts"]) == ARTIFACTS,
            "Replay identity, lineage and inventory",
        )
        verify_files(folder, end["artifacts"])
        require(start["job_sha256"] == end["artifacts"]["job.json"], "Replay job pin")
        if runner is not None:
            require(start["runner_sha256"] == digest(runner), "Replay runner source pin")
        replay_job = read(folder / "job.json")
        require(
            start["command"] == arm["command"] and original_job["mtp"] is True
            and replay_job == dict(original_job, mtp=False, draft_depth=0, draft_model=None),
            "Same benchmark command and job, with MTP off",
        )
        expected = [bundle.m["model"]["gguf"], arm["binary"], *arm["libraries"], arm["draft_model"]]
        require(start["artifacts"][:len(expected)] == expected, "Model, adapter, library and head pins")
        inputs = start["artifacts"][len(expected):]
        require(len(inputs) == 2, "Prompt and reference pins")
        for item, key in zip(inputs, ("tokens", "reference"), strict=True):
            require(
                item["sha256"] == lane[key]["sha256"]
                and Path(item["path"]).as_posix().endswith("/" + lane[key]["path"]),
                "Input pin relates to archived fixture",
            )
        require(inputs[0]["path"] == original_job["input_files"][0], "Pinned prompt is used")
        replayed = list(lines(folder / "stdout.jsonl"))
        for r in replayed:
            request = r["requests"][0]
            require(
                request["context_capacity"] == replay_job["context_capacity"]
                and request["actual_input"] == replay_job["input_tokens"]
                and request["actual_output"] == replay_job["output_tokens"]
                and r["observed"]["configuration"] == replay_job["configuration"]
                and r["observed"]["options"] == replay_job["options"],
                "Replay settings and lengths",
            )
        checks = comparisons(reference, replayed, scored)
        require(checks == end["comparisons"], "Recomputed replay comparisons")
        receipts.append(dict(replay_id=replay_id, comparisons=checks))
    return receipts


def replay_files(work, runner=None):
    for receipt in verify(work, runner):
        directory = work / "replay" / f"conversation-10k-mtp-off-{receipt['replay_id']}"
        yield from (directory / name for name in sorted(ARTIFACTS | {"complete.json"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    for replay in verify(args.work, args.runner):
        print(replay)

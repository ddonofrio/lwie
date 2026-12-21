"""Validate the two-engine score probe using only restored text evidence."""

import argparse
from pathlib import Path
from uuid import UUID

from score_replay import IDS, INDEX, verified_probes
from tools.metrics import require
from tools.validate import digest, lines, read
from verify_replay import ARTIFACTS, verify, verify_files

SCORE_ARTIFACTS = ARTIFACTS | {"receipt.json"}


def verify_scores(work, runner=None):
    replay = verify(work, runner)
    require(len(replay) == 1, "Identify the original non-MTP replay")
    root = work / "replay"
    sources = {
        "stock": work / "preflight-d" / "conversation-10000-lane1",
        "lwie": root / f"conversation-10k-mtp-off-{replay[0]['replay_id']}",
    }
    stock = sources["stock"]
    row = next(r for r in lines(stock.parent / "attempts.jsonl")
               if r["name"] == stock.name and r["visit"] == "first")
    require(row["status"] == "completed", "Frozen stock reference visit")
    verify_files(stock, {f: row["evidence"][f] for f in ("job.json", "stdout.jsonl")})
    attempts = sorted(root.glob("conversation-10k-scores-*"))
    require(bool(attempts), "Score diagnostics evidence")
    result = []
    for directory in attempts:
        require(directory.name == f"conversation-10k-scores-{UUID(directory.name.removeprefix('conversation-10k-scores-'))}",
                "Score diagnostic identity")
        complete = read(directory / "complete.json")
        require(complete["scored"] is False, "Unscored diagnostic")
        all_outputs = {}
        all_scores = {}
        for name, source in sources.items():
            target = directory / name
            start, end = (read(target / f) for f in ("start.json", "receipt.json"))
            require(end["exit_code"] == 0 and set(end["artifacts"]) == ARTIFACTS, "Complete adapter evidence")
            verify_files(target, end["artifacts"])
            original = read(source / "job.json")
            job = read(target / "job.json")
            require(
                start["scored"] is False
                and start["job_sha256"] == end["artifacts"]["job.json"]
                and start["source_job_sha256"] == digest(source / "job.json")
                and start["source_stdout_sha256"] == digest(source / "stdout.jsonl")
                and len(start["command"]) == 1 and start["command"][0] in start["refs"],
                "Pinned diagnostic inputs and original visit lineage",
            )
            if name == "stock":
                require(job == original, "Original stock job")
                pins = dict((path, sha) for sha, path in (line.split() for line in (work / "pins").read_text().splitlines()))
                provenance = Path(job["model"]).parent
                for path in [job["model"], *job["libraries"]]:
                    require(start["refs"][path] == pins[str(Path(path).relative_to(provenance))], "Same stock model and libraries")
            else:
                require(job == dict(original, libraries=job["libraries"]) and len(job["libraries"]) == 1
                        and job["libraries"][0] in start["refs"], "Same LWIE job and pinned diagnostic module")
                old = read(source / "start.json")
                require(start["command"] == old["command"] and all(
                    start["refs"][ref["path"]] == ref["sha256"] for ref in old["artifacts"]
                ), "Same SDK executable and original LWIE priors")
            all_outputs[name], all_scores[name] = verified_probes(target, list(lines(source / "stdout.jsonl")), original)
            require(all_scores[name] == complete[name], "Recomputed score observations")
            expected = IDS[0] if name == "stock" else IDS[1]
            require(all(p["selected"] == expected for p in all_scores[name]),
                    "Recorded greedy selection agrees with the original output")
        for stock_out, lwie_out in zip(all_outputs["stock"], all_outputs["lwie"], strict=True):
            require(stock_out["outputs"][0]["ids"][:INDEX] == lwie_out["outputs"][0]["ids"][:INDEX],
                    "Identical generated prefix")
        result.append(dict(directory=directory.name, **all_scores))
    return result


def score_files(work, runner=None):
    for result in verify_scores(work, runner):
        directory = work / "replay" / result["directory"]
        yield directory / "complete.json"
        for name in ("stock", "lwie"):
            yield from (directory / name / artifact for artifact in sorted(SCORE_ARTIFACTS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    for result in verify_scores(args.work, args.runner):
        print(result)

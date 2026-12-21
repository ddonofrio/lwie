"""Capture two score rows from each diagnostic adapter using preserved greedy jobs."""

import argparse
import math
import struct
import time
from pathlib import Path
from uuid import uuid4

from tools.metrics import require
from tools.runner import capture, clock, identity, snapshot
from tools.validate import digest, lines, parse, read, utc, write
from verify_replay import VISITS, verify

INDEX = 770
IDS = [49813, 29262]


def float32(bits):
    require(type(bits) is int and 0 <= bits < 2**32, "FP32 bits")
    value = struct.unpack("!f", struct.pack("!I", bits))[0]
    require(math.isfinite(value), "Finite diagnostic candidate score")
    return value


def verified_probes(directory, baseline, original_job):
    records = list(lines(directory / "stdout.jsonl"))
    require([r["visit"] for r in records] == VISITS, "Diagnostic visit order")
    stderr = (directory / "stderr.txt").read_bytes().splitlines()
    tag = b"score-probe "
    probes = [parse(line[len(tag):]) for line in stderr if line.startswith(tag)]
    require([p["visit"] for p in probes] == VISITS, "One probe per visit")
    for observation, original, probe in zip(records, baseline, probes, strict=True):
        request = observation["requests"][0]
        require(
            observation["outputs"] == original["outputs"]
            and observation["mtp_enabled"] is False
            and request["context_capacity"] == original_job["context_capacity"]
            and request["actual_input"] == original_job["input_tokens"]
            and request["actual_output"] == original_job["output_tokens"]
            and observation["observed"]["configuration"] == original_job["configuration"]
            and observation["observed"]["options"] == original_job["options"],
            "Instrumented replay matches the original path and full output",
        )
        require(
            probe["index"] == INDEX and probe["position"] == original_job["input_tokens"] + INDEX
            and probe["ids"] == IDS and len(probe["score_bits"]) == len(IDS)
            and probe["selected"] == observation["outputs"][0]["ids"][INDEX]
            and probe["selected"] in IDS,
            "Probe position, candidates and selected token",
        )
        scores = [float32(value) for value in probe["score_bits"]]
        pair_max = scores[IDS.index(probe["selected"])] == max(scores)
        if "kept_bits" in probe:
            require(
                all(kept in (exact, 0xFF800000) for kept, exact in zip(probe["kept_bits"], probe["score_bits"], strict=True))
                and probe["kept_bits"][IDS.index(probe["selected"])] == probe["score_bits"][IDS.index(probe["selected"])],
                "LWIE selected score came from the original kept logits",
            )
        probe.update(scores=scores, selected_is_pair_max=pair_max, stock_id_minus_lwie_id=scores[0] - scores[1])
    return records, probes


def capture_one(root, name, source, executable, library, assets, timeout):
    original = read(source / "job.json")
    job = original.copy()
    if library is not None:
        job["libraries"] = [str(library)]
    require(job["mtp"] is False and job["concurrency"] == 1, "Original single-lane greedy job")
    refs = {str(executable): digest(executable), **assets}
    if library is not None:
        refs[str(library)] = digest(library)
    stamps = {path: identity({"path": path}) for path in refs}
    require(all(digest(Path(path)) == sha and identity({"path": path}) == stamps[path]
                for path, sha in refs.items()), "Pinned diagnostic and original binaries and inputs")
    directory = root / name
    directory.mkdir()
    write(directory / "job.json", job, "xb")
    base = clock(), time.time_ns()
    write(directory / "start.json", dict(
        at=utc(), scored=False, command=[str(executable)], refs=refs,
        job_sha256=digest(directory / "job.json"), source_job_sha256=digest(source / "job.json"),
        source_stdout_sha256=digest(source / "stdout.jsonl"), host=snapshot(base),
    ), "xb")
    print(utc(), name, directory, flush=True)
    code = capture([str(executable)], directory, timeout)
    write(directory / "after.json", snapshot(base), "xb")
    write(directory / "receipt.json", dict(exit_code=code, at=utc(), artifacts={p.name: digest(p) for p in directory.iterdir()}), "xb")
    require(code == 0, f"Diagnostic adapter failed: {directory}")
    return verified_probes(directory, list(lines(source / "stdout.jsonl")), original)


def replay(work, stock_adapter, lwie_module):
    replay_id = verify(work)[0]["replay_id"]
    lwie_source = work / "replay" / f"conversation-10k-mtp-off-{replay_id}"
    lwie_start = read(lwie_source / "start.json")
    lwie_adapter = Path(lwie_start["command"][0])
    stock = work / "preflight-d" / "conversation-10000-lane1"
    attempt = next(r for r in lines(stock.parent / "attempts.jsonl")
                   if r["name"] == stock.name and r["visit"] == "first")
    require(attempt["status"] == "completed" and all(
        digest(stock / name) == attempt["evidence"][name] for name in ("job.json", "stdout.jsonl")
    ), "Pinned original stock observation")
    stock_pins = dict((path, sha) for sha, path in (line.split() for line in (work / "pins").read_text().splitlines()))
    stock_job = read(stock / "job.json")
    stock_tokens = Path(stock_job["input_files"][0])
    token_pin = next(ref["sha256"] for ref in lwie_start["artifacts"] if ref["path"] == read(lwie_source / "job.json")["input_files"][0])
    require(digest(stock_tokens) == token_pin, "Identical original prompt IDs")
    stock_assets = {}
    for path in [stock_job["model"], *stock_job["libraries"]]:
        stock_assets[path] = stock_pins[str(Path(path).relative_to(work))]
    stock_assets[str(stock_tokens)] = token_pin
    lwie_assets = {ref["path"]: ref["sha256"] for ref in lwie_start["artifacts"]}
    root = work / "replay" / f"conversation-10k-scores-{uuid4()}"
    root.mkdir()
    actual_stock, stock_scores = capture_one(root, "stock", stock, stock_adapter, None, stock_assets, 1400)
    actual_lwie, lwie_scores = capture_one(root, "lwie", lwie_source, lwie_adapter, lwie_module, lwie_assets, 1400)
    for a, b in zip(actual_stock, actual_lwie, strict=True):
        require(a["outputs"][0]["ids"][:INDEX] == b["outputs"][0]["ids"][:INDEX], "Identical generated prefix")
    write(root / "complete.json", dict(at=utc(), scored=False, stock=stock_scores, lwie=lwie_scores), "xb")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("stock_adapter", type=Path)
    parser.add_argument("lwie_module", type=Path)
    args = parser.parse_args()
    print(replay(*(p.resolve() for p in (args.work, args.stock_adapter, args.lwie_module))), flush=True)

"""Record and replay the unscored single-lane stock references."""

import os
from pathlib import Path
from uuid import UUID, uuid4

from shapes import verify_batch
from stock.check_parallel import check_visit
from tools.metrics import require
from tools.runner import capture, snapshot
from tools.validate import digest, encode, inside, lines, read, tokens, utc, write


VISITS = ("first", "reset")
TIMEOUT_S = 1400


def plan_keys(shape, spec):
    keys = [f"code-{shape.length}-lane{i}" for i in range(1, max(shape.counts) + 1)]
    require(spec["capacity"] == shape.capacity and spec["cases"] == keys
            and set(spec["inputs"]) == set(keys), "Frozen reference cases and capacity")
    require(len({spec["inputs"][key]["tokens"]["sha256"] for key in keys}) == len(keys),
            "Independent reference inputs")
    return keys


def input_file(w, shape, spec, key):
    record = spec["inputs"][key]
    pin = record["tokens"]
    path = inside(w / "source", pin["path"])
    ids = read(path)
    require(digest(path) == pin["sha256"] and record["input_ids"] == shape.length
            and tokens(ids) and len(ids) == shape.length, "Pinned reference token IDs")
    return path


def arguments(shape, spec, token_path):
    engine = spec["engine"]
    return dict(
        model=spec["model"]["path"], input_files=[str(token_path)],
        libraries=[pin["path"] for pin in engine["libraries"]],
        configuration=spec["configuration"], generation=spec["generation"],
        options=engine["options"], explicit=False, decoding="greedy",
        concurrency=1, context_capacity=shape.capacity, input_tokens=shape.length,
        output_tokens=1024, mtp=False, draft_depth=0, draft_model=None,
    )


def native_output(shape, job, rows):
    require(len(rows) == len(VISITS), "Exactly two stock visits")
    for visit, raw in zip(VISITS, rows):
        check_visit(job, raw, visit)
        verify_batch(shape, 1, raw["requests"], False)
        observed = raw["observed"]
        require(
            all(observed[field] == job[field] for field in ("configuration", "generation", "options"))
            and observed["selection"] == "automatic", "Effective reference settings",
        )
    require(rows[0]["batch_end_ns"] <= rows[1]["batch_start_ns"], "Reference visit chronology")
    reference = rows[0]["outputs"][0]
    require(rows[1]["outputs"] == [reference], "Reference divergence in token IDs or bytes")
    return reference


def evidence_files(folder):
    files = [p for p in folder.iterdir() if p.is_file()]
    require(not any(p.is_symlink() for p in files), "Evidence file is a symlink")
    return {p.name: digest(p) for p in sorted(files)}


def append_attempt(path, rows):
    with path.open("ab") as fd:
        fd.write(b"".join(encode(row) for row in rows))
        fd.flush()
        os.fsync(fd.fileno())


def pairs(preflight, keys):
    rows = list(lines(preflight / "attempts.jsonl"))
    require(len(rows) % 2 == 0, "Incomplete reference ledger pair")
    result = {key: [] for key in keys}
    run_ids = set()
    for first, reset in zip(rows[::2], rows[1::2]):
        require((first["visit"], reset["visit"]) == VISITS
                and all(first[k] == reset[k] for k in first if k not in {"visit", "run_id"})
                and first.keys() == reset.keys(), "Reference ledger pair")
        key = first["name"]
        require(key in result, "Unknown reference attempt")
        for r in (first, reset):
            run_id = r["run_id"]
            require(str(UUID(run_id)) == run_id and run_id not in run_ids, "Invalid reference run ID")
            run_ids.add(run_id)
        path = first["attempt"]
        if not result[key]:
            expected = key
        else:
            expected = f"{key}/attempt-{first['run_id']}"
        require(path == expected and first["status"] in {"completed", "failed"},
                "Invalid reference attempt path or status")
        result[key].append((first, reset))
    return result


def existing(w, shape, spec, key, plan_sha, attempts):
    folder = w / "preflight"
    root = folder / key
    actual = set()
    if root.exists():
        require(root.is_dir() and not root.is_symlink(), "Invalid reference attempt root")
        actual.add(key)
        actual.update(str(p.relative_to(folder)) for p in root.iterdir() if p.is_dir())
    require(actual == {a[0]["attempt"] for a in attempts}, "Unregistered reference attempt")
    found = None
    pin = spec["inputs"][key]["tokens"]
    for first, reset in attempts:
        attempt = folder / first["attempt"]
        require(attempt.is_dir() and not attempt.is_symlink(), "Invalid reference attempt directory")
        require(first["manifest_sha256"] == plan_sha, "Reference plan digest")
        require(first["evidence"] == evidence_files(attempt), "Evidence digest for reference attempt")
        start = read(inside(attempt, "start.json"))
        after = read(inside(attempt, "after.json"))
        job = read(inside(attempt, "job.json"))
        require(start["name"] == key and start["manifest_sha256"] == plan_sha
                and start["started_at"] == first["started_at"] and start["first"] == first["run_id"]
                and start["reset"] == reset["run_id"] and start["input_sha256"] == pin["sha256"]
                and first["ended_at"] >= first["started_at"], "Reference attempt identity")
        original = Path(start["input_file"])
        relative = Path("source") / pin["path"]
        require(original.is_absolute() and original.parts[-len(relative.parts):] == relative.parts
                and job == arguments(shape, spec, original), "Archived reference job")
        if first["status"] == "failed":
            require(first["error"] and first["reference_sha256"] is None, "Failed attempt evidence")
            continue
        required = {"start.json", "after.json", "job.json", "stdout.jsonl", "stderr.txt",
                    "rss.json", "reference.json"}
        require(found is None and first["error"] is None and first["exit_code"] == 0
                and required <= first["evidence"].keys(), "Completed reference evidence")
        raw = list(lines(attempt / "stdout.jsonl"))
        result = native_output(shape, job, raw)
        require(start["host"]["pressure"] == "1" and "AC Power" in start["host"]["power"]
                and start["host"]["monotonic_ns"] <= raw[0]["batch_start_ns"]
                and raw[-1]["batch_end_ns"] <= after["monotonic_ns"], "Host visit chronology")
        saved = inside(attempt, "reference.json")
        require(read(saved) == result and digest(saved) == first["reference_sha256"],
                "Recorded reference digest and output")
        found = (result, first["reference_sha256"])
    return found


def target_path(w, key):
    return w / "source" / "inputs" / f"{key}-ref.json"


def publish(target, result):
    temp = target.with_name(f".{target.name}.{uuid4()}")
    try:
        write(temp, result, "xb")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def reference(w, shape, spec, key, base, plan):
    """Reuse a recorded reference or launch one off-arm stock process."""
    w, plan = Path(w), Path(plan)
    keys = plan_keys(shape, spec)
    require(key in keys and read(plan) == spec, "Frozen reference plan")
    plan_sha = digest(plan)
    token_path = input_file(w, shape, spec, key)
    folder = w / "preflight"
    attempts = pairs(folder, keys)[key]
    saved = existing(w, shape, spec, key, plan_sha, attempts)
    target = target_path(w, key)
    if saved is not None:
        result, checksum = saved
        if not target.exists():
            publish(target, result)
        require(digest(target) == checksum and read(target) == result, "Published reference digest")
        return result
    require(not target.exists(), "Unregistered reference")

    first_id, reset_id = (str(uuid4()) for _ in VISITS)
    relative = key if not attempts else f"{key}/attempt-{first_id}"
    attempt = folder / relative
    attempt.mkdir()
    job = arguments(shape, spec, token_path)
    write(attempt / "job.json", job)
    start = dict(name=key, manifest_sha256=plan_sha, started_at=utc(),
                 first=first_id, reset=reset_id, input_file=str(token_path),
                 input_sha256=spec["inputs"][key]["tokens"]["sha256"])
    exit_code, result, error = None, None, None
    try:
        start["host"] = snapshot(base)
        require(start["host"]["pressure"] == "1" and "AC Power" in start["host"]["power"],
                "Stock reference needs normal pressure and AC power")
        write(attempt / "start.json", start)
        exit_code = capture(spec["engine"]["command"], attempt, TIMEOUT_S)
        require(exit_code == 0, f"Stock exit {exit_code}")
        raw = list(lines(attempt / "stdout.jsonl"))
        result = native_output(shape, job, raw)
        write(attempt / "reference.json", result, "xb")
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        if not (attempt / "start.json").exists():
            write(attempt / "start.json", start)
        try:
            after = snapshot(base)
            if error is None:
                require(start["host"]["monotonic_ns"] <= raw[0]["batch_start_ns"]
                        and raw[-1]["batch_end_ns"] <= after["monotonic_ns"], "Host visit chronology")
        except BaseException as exc:
            after = dict(error=repr(exc))
            if error is None:
                error = repr(exc)
                raise
        finally:
            write(attempt / "after.json", after)
            status = "completed" if error is None else "failed"
            ended_at = utc()
            files = evidence_files(attempt)
            shared = dict(
                name=key, attempt=relative, started_at=start["started_at"], ended_at=ended_at,
                status=status, error=error, exit_code=exit_code,
                manifest_sha256=plan_sha, evidence=files,
                reference_sha256=files["reference.json"] if error is None else None,
            )
            append_attempt(folder / "attempts.jsonl", [
                dict(shared, visit=visit, run_id=start[visit]) for visit in VISITS
            ])
    publish(target, result)
    return result


def verify_references(w, shape):
    """Verify all attempts and their published outputs with only archived files."""
    w = Path(w)
    folder = w / "preflight"
    plan = folder / "plan.json"
    spec = read(plan)
    plan_sha = digest(plan)
    keys = plan_keys(shape, spec)
    attempts = pairs(folder, keys)
    outputs = {}
    for key in keys:
        input_file(w, shape, spec, key)
        saved = existing(w, shape, spec, key, plan_sha, attempts[key])
        require(saved is not None, f"Missing completed reference {key}")
        result, checksum = saved
        target = inside(w / "source", f"inputs/{key}-ref.json")
        require(read(target) == result and digest(target) == checksum, "Published reference digest")
        outputs[key] = result
    return outputs

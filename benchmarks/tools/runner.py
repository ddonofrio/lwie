"""Execute a frozen, locally reviewed adapter command. One process at a time."""

import ctypes
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tools.aggregate import controls
from tools.ledger import Ledger
from tools.metrics import mtp_totals, require, windows
from tools.validate import (
    MEMORY,
    PHASES,
    Bundle,
    check,
    digest,
    inside,
    parse,
    read,
    validate,
    write,
)


def freeze(path, root):
    m = read(path)
    check("experiment", m)
    require(not m["synthetic"], "Use the offline fixture path for simulations")
    dst = root / m["experiment_id"]
    root.mkdir(exist_ok=True, parents=True)
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp) / "bundle"
            work.mkdir()
            refs = [m["figures"]] + [
                l[k]
                for c in m["cases"]
                for l in c["lanes"]
                for k in ("tokens", "reference")
            ]
            for ref in refs:
                name = ref["path"]
                require(
                    not Path(name).is_absolute()
                    and ".." not in Path(name).parts
                    and (name == "figures-v1.json" or Path(name).parts[0] == "inputs"),
                    "Use bundle-relative inputs",
                )
                source = inside(path.parent, name)
                (work / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source, work / name)
            shutil.copyfile(path, work / "experiment.json")
            (work / "manifest.sha256").write_text(digest(path) + "\n")
            Bundle(work)
            work.rename(dst)
    bundle = Bundle(dst)
    require(
        digest(path) == bundle.sha,
        "Use a new linked experiment ID for changed protocols",
    )
    return bundle


def clock():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


if sys.platform == "darwin":
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def sample(pid):
    """proc_taskinfo begins with virtual and resident sizes in bytes."""
    if sys.platform == "darwin":
        data = (ctypes.c_uint64 * 16)()
        if libproc.proc_pidinfo(pid, 4, 0, data, ctypes.sizeof(data)) >= 16:
            return data[1]
    elif sys.platform == "linux":
        try:
            return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf(
                "SC_PAGE_SIZE"
            )
        except (OSError, IndexError):
            return None


def snapshot(start):
    def get(*command):
        try:
            return (
                subprocess.check_output(
                    command, timeout=4, stderr=subprocess.STDOUT, text=True
                ).strip()
                or "Sensor returned an empty reading"
            )
        except (OSError, subprocess.SubprocessError) as err:
            return str(err)

    elapsed = clock() - start[0]
    state = dict(
        monotonic_ns=clock(),
        drift=time.time_ns() - start[1] - elapsed,
        clock_resolution_ns=round(time.clock_getres(time.CLOCK_MONOTONIC) * 1e9),
        load=os.getloadavg(),
    )
    if sys.platform == "darwin":
        return dict(
            state,
            thermal=get("pmset", "-g", "therm"),
            pressure=get("sysctl", "-n", "kern.memorystatus_vm_pressure_level"),
            vm=get("vm_stat"),
            power=get("pmset", "-g", "batt"),
        )
    return dict(
        state,
        thermal=get("cat", "/sys/class/thermal/thermal_zone0/temp"),
        pressure=get("cat", "/proc/pressure/memory"),
        power=get("cat", "/sys/class/power_supply/AC/online"),
    )


def identity(ref):
    path = Path(ref["path"])
    require(path.is_absolute(), "Use absolute binary and GGUF paths")
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def pins(b):
    refs = [b.m["model"]["gguf"]]
    for k, e in b.m["engines"].items():
        if any(
            c["case_id"] not in e["unsupported"] and k in c["arms"]
            for c in b.cases.values()
        ):
            refs.extend([e["binary"], *e["libraries"]])
            if e["draft_model"]:
                refs.append(e["draft_model"])
    out = {}
    for ref in refs:
        key = ref["path"]
        if key in out:
            require(out[key][0] == ref, "Conflicting digests")
            continue
        stamp = identity(ref)
        require(
            digest(Path(key)) == ref["sha256"] and identity(ref) == stamp,
            "Pinned binary, library or model digest",
        )
        out[key] = (ref, stamp)
    return out


def job(b, ev):
    c = b.cases[ev["case_id"]]
    e = b.m["engines"][ev["engine"]]
    return dict(
        model=b.m["model"]["gguf"]["path"],
        libraries=[r["path"] for r in e["libraries"]],
        configuration=b.m["configuration"],
        generation=b.m["generation"],
        options=e["options"],
        mtp=e["mtp"],
        draft_depth=e["draft_depth"],
        draft_model=e["draft_model"],
        explicit=ev["phase"] == "default-check" and ev["order"] == 2,
        input_files=[str(inside(b.root, l["tokens"]["path"])) for l in c["lanes"]],
        **{
            k: c[k]
            for k in (
                "decoding",
                "input_tokens",
                "output_tokens",
                "context_capacity",
                "concurrency",
            )
        },
    )


def memory(obs, rss, missing):
    bounds = windows(
        dict(
            obs,
            actual_concurrency=len(obs["requests"]),
            clock_id=obs["observed"]["clock"],
        )
    )["generation"]
    sampled = [(t, v) for t, v in rss if t <= obs["batch_end_ns"]]
    during = [v for t, v in sampled if bounds and bounds[0] <= t <= bounds[1]]
    mem = dict(
        resident_bytes=sampled[-1][1] if sampled else None,
        peak_bytes=max((v for t, v in rss), default=None),
        generation_peak_bytes=max(during, default=None),
        gpu_allocated_bytes=obs.pop("gpu_allocated_bytes", None),
        scope="process",
        method="Process RSS at 50 ms target cadence via "
        + ("proc_pidinfo" if sys.platform == "darwin" else "statm"),
    )
    for k in MEMORY:
        if mem[k] is None:
            missing["memory." + k] = (
                "Device counter unavailable"
                if k == "gpu_allocated_bytes"
                else "RSS sampling missed this phase"
            )
    obs.update(memory=mem, rss=rss)


def native_counters(steps, depth, budget=None):
    totals = mtp_totals(steps, depth, budget)
    totals.pop("accepted_per_verification")
    totals.pop("acceptance_fraction")
    return dict(steps=steps, **totals)


def normalize(raw, visit, rss, b, c):
    require(raw["visit"] == visit, "Native visit order")
    for x in raw["requests"]:
        x.setdefault("clock_id", raw["observed"]["clock"])
        if "mtp" not in x:
            steps = x.pop("mtp_steps", [])
            x["mtp"] = native_counters(
                steps, raw["observed"]["draft_depth"], c["output_tokens"] - 1
            )
            if raw["mtp_enabled"]:
                require(
                    sum(s["accepted"] + s["fallback"] + s["bonus"] for s in steps)
                    == x["actual_output"] - 1,
                    "Draft and output lengths",
                )
    raw["observed"]["input_sha256"] = [
        digest(inside(b.root, l["tokens"]["path"])) for l in c["lanes"]
    ]
    missing = raw.setdefault("missing_reasons", {})
    if visit == "reset":
        missing["load_ns"] = "Uses resident weights"
    if "energy" not in raw:
        raw["energy"] = dict.fromkeys(PHASES)
        for k in PHASES:
            missing["energy." + k] = b.p["energy"]
    raw.setdefault("traces", {})
    memory(raw, rss, missing)
    return raw


def capture(command, d, timeout):
    rss = []
    with (
        (d / "job.json").open("rb") as stdin,
        (d / "stdout.jsonl").open("wb") as out,
        (d / "stderr.txt").open("wb") as err,
    ):
        proc = subprocess.Popen(
            command,
            stdin=stdin,
            stdout=out,
            stderr=err,
            start_new_session=True,
            env={
                k: os.environ[k]
                for k in ("PATH", "TMPDIR", "HOME", "LANG")
                if k in os.environ
            },
        )
        try:
            until = clock() + timeout * 10**9
            while proc.poll() is None:
                t = clock()
                value = sample(proc.pid)
                if value is not None:
                    rss.append([t, value])
                if t >= until:
                    raise TimeoutError("Adapter deadline exceeded")
                try:
                    proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    pass
            return proc.returncode
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            write(d / "rss.json", rss)


def launch(b, log, ev, refs, base):
    e = b.m["engines"][ev["engine"]]
    c = b.cases[ev["case_id"]]
    reason = e["unsupported"].get(c["case_id"])
    starts = log.begin(
        ev,
        dict.fromkeys(
            ("thermal", "pressure", "power", "drift"), "Capability check only"
        )
        if reason
        else snapshot(base),
    )
    if reason:
        return [log.finish(s, status="unsupported", error=reason) for s in starts]
    d = b.directory(starts[0])
    problem = None
    status = "failed"
    code = None
    try:
        require(
            all(identity(ref) == stamp for ref, stamp in refs.values()),
            "Build identity changed",
        )
        write(d / "job.json", job(b, ev))
        write(
            d / "pins.json",
            dict(command=e["command"], verified=[ref for ref, stamp in refs.values()]),
        )
        code = capture(e["command"], d, b.p["timeout_s"])
        if code:
            problem = (
                f"Adapter exit {code}. "
                + (d / "stderr.txt").read_text(errors="replace")[-1200:]
            )
    except (OSError, ValueError, KeyboardInterrupt) as ex:
        problem = str(ex) or "Stopped by operator"
        if isinstance(ex, TimeoutError):
            status = "timeout"
        if isinstance(ex, KeyboardInterrupt):
            status = "interrupted"
    end = snapshot(base)
    output = (
        (d / "stdout.jsonl").read_bytes().splitlines()
        if (d / "stdout.jsonl").exists()
        else []
    )
    if len(output) > 2:
        problem = "Expected one observation per visit"
    rows = []
    for i, s in enumerate(starts):
        dest = b.directory(s)
        write(dest / "after.json", end)
        if i:
            write(
                dest / "process.json",
                dict(first_run_id=starts[0]["run_id"], exit_code=code),
            )
        if i < len(output) and (not problem or (i == 0 and len(output) <= 2)):
            try:
                obs = normalize(
                    parse(output[i]), s["visit"], read(d / "rss.json"), b, c
                )
                rows.append(log.finish(s, obs))
                continue
            except (KeyError, ValueError, TypeError, IndexError, OverflowError) as ex:
                problem = "Adapter observation: " + str(ex)
        rows.append(
            log.finish(
                s, status=status, error=problem or "Adapter exited before this visit"
            )
        )
    if status == "interrupted":
        raise KeyboardInterrupt
    return rows


def execute(b):
    require(
        not b.m["synthetic"] and b.p["clock"] == "CLOCK_MONOTONIC",
        "Measured monotonic experiments only",
    )
    with (b.root.parent / ".machine.lock").open("a") as machine, Ledger(b) as log:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log.recover()
        rows = validate(b)
        base = (clock(), time.time_ns())
        refs = pins(b)
        for ev in b.events.values():
            if (ev["trial_id"], "first") in log.started:
                continue
            bad = [
                r
                for r in rows
                if r["status"] not in ("completed", "unsupported")
                and r["phase"] in ("aa", "default-check", "warmup")
            ]
            if bad:
                print(
                    "Stopped at control", bad[0]["run_id"], bad[0]["error"], flush=True
                )
                return False
            if ev["phase"] == "warmup" and ev["order"] == ev["iteration"] == 1:
                for v in b.p["visits"]:
                    error = controls(b, b.cases[ev["case_id"]], rows, v)
                    if error:
                        print(
                            "Stopped at calibration",
                            ev["case_id"],
                            v,
                            error,
                            flush=True,
                        )
                        return False
            if ev["iteration"]:
                time.sleep(b.p["rest_s"])
            print(ev["trial_id"], ev["case_id"], ev["engine"], flush=True)
            result = launch(b, log, ev, refs, base)
            rows.extend(result)
            for r in result:
                print(
                    r["visit"],
                    r["status"],
                    r["error"] or r["batch_end_ns"] - r["batch_start_ns"],
                    flush=True,
                )
        return True

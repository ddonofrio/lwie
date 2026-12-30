"""Build, check and run the study on the Mac, one process at a time.

  battery.py WORK build --revision SHA --model GGUF --head GGUF
  battery.py WORK pilot       one short process of each LWIE build
  battery.py WORK measure     resumes; a file WORK/stop ends it before the next process
"""

import argparse
import ctypes
import fcntl
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import tarfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from cases import (BASE, DEFAULT, EXACT, FOUND, LONG, LWIE, LWIE_MTP, OUTPUT, SERIES, STOCK, TRIES, schedule)
from archive import member_name
from measure import exclusion
from preflight import CONFIG, GEN, capabilities
from results import observe
from tools import steady
from tools.metrics import require
from tools.runner import clock, snapshot
from tools.validate import HOME, digest, read, utc, write

STOCK_REV = "7b923e60af99239b876f33c192b736623ab573cf"
SETTLE = 1800
DEADLINE = 1400
LEAVE_DISK = 4 * 1024**3
# Beside the model and its lanes: the prediction head, the scratch of the prompt blocks and one GiB to spare.
EXTRA_BYTES = 840_000_000 + 810_000_000 + 1024**3
EXPERIMENTS = dict(individual="data/evidence/m5-omnicoder-v2", pair="parallel-data/evidence/m5-omnicoder-v2-parallel-51200",
                   scale="parallel-data/evidence/m5-omnicoder-v2-scaling-12288")


def source_of(case):
    """The part of the first study that holds the stock engine and the inputs of a case."""
    return "individual" if case.single else "pair" if case.group == "pair" else "scale"


def published(source):
    return read(BASE / EXPERIMENTS[source] / "experiment.json")


# Builds ---------------------------------------------------------------------

def build(work, revision, model, head):
    """Compile the measured revision three times: as it is, with the fixed draft depth and with the driver of several requests."""
    require(not work.exists() or not any(work.iterdir()), "An empty work folder")
    require(not str(work).startswith(("/Users", "/home")), "A work folder outside the home folders")
    repo = SERIES.parents[2]
    git = lambda *a: subprocess.check_output(["git", "-C", str(repo), *a], text=True).strip()
    commit = git("rev-parse", revision + "^{commit}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LWIE_")} | {"CARGO_TARGET_DIR": str(work / "target")}
    instrument = ""
    for name in ("plain", "mtp", "several"):
        tree = work / "src" / ("driver" if name == "several" else "engine") / commit
        if not tree.exists():
            tree.mkdir(parents=True)
            data = subprocess.run(["git", "-C", str(repo), "archive", commit], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-xf", "-", "-C", str(tree)], input=data, check=True)
        if name == "several":
            instrument = subprocess.run([os.sys.executable, "-B", str(SERIES / "parallel/install.py"), str(tree)],
                                        capture_output=True, check=True, text=True).stdout
        features = [] if name == "plain" else ["--features", "lwie-module-qwen35/bench-mtp"]
        subprocess.run(["cargo", "build", "--locked", "--release", *features, "-p", "lwie-module-qwen35", "-p", "lwie",
                        "--example", "benchmark", "--lib"], cwd=tree, env=env, check=True)
        folder = work / "bin" / name
        folder.mkdir(parents=True)
        for file in ("examples/benchmark", "liblwie_module_qwen35.dylib"):
            shutil.copy2(work / "target/release" / file, folder)
    shutil.rmtree(work / "target")
    # The module looks for a head beside the model and behind links. APFS clones keep one folder free of it.
    for folder, files in (("plain", {"model.gguf": model}), ("default", {"model.gguf": model, "nextn-only.gguf": head}),
                          ("heads", {"head.gguf": head})):
        (work / folder).mkdir()
        for name, path in files.items():
            subprocess.run(["cp", "-c", str(path), str(work / folder / name)], check=True)
    run = lambda *a: subprocess.check_output(a, text=True).strip()
    rust = run("rustc", "--version", "--verbose").splitlines()
    stamp = datetime.fromisoformat(git("show", "-s", "--format=%cI", commit)).astimezone(timezone.utc)
    write(work / "builds.json", dict(
        version=re.search(r'^version = "([^"]+)"', git("show", f"{commit}:Cargo.toml"), re.M)[1], commit=commit,
        committed=stamp.isoformat().replace("+00:00", "Z"), instrument=instrument.splitlines(),
        compiler=f"{rust[0]}, {next(x for x in rust if x.startswith('LLVM')).replace(' version:', '')}",
        system=f"macOS {run('sw_vers', '-productVersion')} ({run('sw_vers', '-buildVersion')})",
        python=platform.python_version(), runner=git("rev-parse", "HEAD"), files={
            str(p.relative_to(work)): digest(p) for folder in ("bin", "plain", "default", "heads")
            for p in sorted((work / folder).rglob("*")) if p.is_file()},
        rule={name: digest(HOME / "tools" / name) for name in ("steady.py", "steady.c")}))
    inputs(work)
    verify(work)
    print("built", commit, flush=True)


def stock(source, arm):
    engine = published(source)["engines"][arm]
    require(engine["commit"] == STOCK_REV, "The pinned stock engine")
    return engine


def verify(work):
    """Every file that a process reads has the digest of its first use."""
    built = read(work / "builds.json")
    for name, sha in built["files"].items():
        require(digest(work / name) == sha, "Built file " + name)
    require(built["rule"] == {name: digest(HOME / "tools" / name) for name in built["rule"]}, "One measuring rule")
    seen = {}
    for source in EXPERIMENTS:
        m = published(source)
        require(built["files"]["plain/model.gguf"] == m["model"]["gguf"]["sha256"], "The weights of the first study")
        for arm in (STOCK, STOCK + "-mtp"):
            engine = stock(source, arm)
            for item in [engine["binary"], *engine["libraries"], *filter(None, [engine["draft_model"]])]:
                if item["path"] not in seen:
                    seen[item["path"]] = digest(Path(item["path"]))
                require(seen[item["path"]] == item["sha256"], "Pinned stock file " + item["path"])
        heads = {e["draft_model"]["sha256"] for e in m["engines"].values() if e["adapter"] == "lwie" and e["draft_model"]}
        require({built["files"]["heads/head.gguf"]} == heads, "The prediction head of the first study")


# Inputs ---------------------------------------------------------------------

def inputs(work):
    """Restore the prompts and stock replies of the first study, and derive the prompts that it lacks."""
    for package, prefixes in (("data", {"individual": "source/inputs/"}),
                              ("parallel-data", {k: f"{k}/source/inputs/" for k in ("pair", "scale")})):
        evidence = BASE / package / "evidence"
        for item in read(evidence / "volumes.json")["volumes"]:
            require(digest(evidence / item["name"]) == item["sha256"], "Published evidence volume")
            with tarfile.open(evidence / item["name"], "r:xz") as archive:
                for info in archive:
                    for source, prefix in prefixes.items():
                        if info.isfile() and info.name.startswith(prefix):
                            target = work / "inputs" / source / Path(member_name(Path(info.name))).name
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(archive.extractfile(info).read())
    lanes = {}
    for source in EXPERIMENTS:
        for case in published(source)["cases"]:
            for number, lane in enumerate(case["lanes"], 1):
                if source == "individual" and case["concurrency"] > 1:
                    continue
                paths = [work / "inputs" / source / Path(lane[k]["path"]).name for k in ("tokens", "reference")]
                require([digest(p) for p in paths] == [lane[k]["sha256"] for k in ("tokens", "reference")], "Published lane")
                lanes[f"{source}-{case['content_class']}-{case['input_tokens']}-{number}"] = [str(p.relative_to(work)) for p in paths]
    (work / "inputs/derived").mkdir(exist_ok=True)

    def derive(name, ids, length):
        require(len(ids) == length, "Length of " + name)
        path = work / "inputs/derived" / f"{name}.json"
        path.write_text(json.dumps(ids))
        lanes[name] = [str(path.relative_to(work)), None]

    # Request k reads the diary turned by 1,100 k tokens, so each one has its own text and the same task.
    ids = read(work / lanes["individual-prose-10000-1"][0])
    head, body, tail = ids[:32], ids[32:-200], ids[-200:]
    for k in range(8):
        derive(f"scale-prose-10000-{k + 1}", head + body[1100 * k:] + body[:1100 * k] + tail, 10_000)
    lanes["scale-prose-10000-1"][1] = lanes["individual-prose-10000-1"][1]
    # The longest prompt goes on with the first files of the corpus before its task.
    ids = read(work / lanes["individual-code-110000-1"][0])
    derive(f"individual-code-{LONG}-1", ids[:-200] + ids[32:32 + LONG - len(ids)] + ids[-200:], LONG)
    write(work / "lanes.json", lanes)


def lanes_of(work, case):
    lanes = read(work / "lanes.json")
    return [lanes[f"{source_of(case)}-{case.kind}-{case.tokens}-{n}"] for n in range(1, case.lanes + 1)]


def job(work, case, arm):
    """The command and the request of one process."""
    mtp = arm.endswith("-mtp")
    if arm.startswith(STOCK):
        engine = stock(source_of(case), arm)
        command, libraries = engine["command"], [p["path"] for p in engine["libraries"]]
        options, draft = engine["options"], engine["draft_model"]
    else:
        folder = work / "bin" / ("several" if not case.single else "mtp" if mtp else "plain")
        command, libraries, options = [str(folder / "benchmark")], [str(folder / "liblwie_module_qwen35.dylib")], {}
        head = work / "heads/head.gguf"
        draft = dict(path=str(head), sha256=read(work / "builds.json")["files"]["heads/head.gguf"]) if mtp else None
    return command, dict(
        model=str(work / ("default" if arm == DEFAULT else "plain") / "model.gguf"),
        input_files=[str(work / tokens) for tokens, _ in lanes_of(work, case)], libraries=libraries, configuration=CONFIG,
        generation=GEN, options=options, explicit=False, decoding="greedy", concurrency=case.lanes, context_capacity=case.capacity,
        input_tokens=case.tokens, output_tokens=OUTPUT, mtp=mtp, draft_depth=4 if mtp else 0, draft_model=draft)


# Memory ---------------------------------------------------------------------

def reader():
    """A function that reads the wired bytes of the whole Mac and the pages that it has swapped out."""
    lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
    lib.mach_host_self.restype = ctypes.c_uint32
    host, page = lib.mach_host_self(), os.sysconf("SC_PAGE_SIZE")
    data = (ctypes.c_uint32 * 128)()

    def level():
        count = ctypes.c_uint32(len(data))
        require(lib.host_statistics64(ctypes.c_uint32(host), 4, data, ctypes.byref(count)) == 0, "Memory counters")
        # vm_statistics64: four 32-bit counts, of which the last is the wired pages, and then 64-bit ones.
        return data[3] * page, ctypes.cast(data, ctypes.POINTER(ctypes.c_uint64))[15]

    text = subprocess.run(["vm_stat"], capture_output=True, check=True, text=True).stdout
    said = [int(re.search(rf"{name}:\s+(\d+)", text)[1]) for name in ("Pages wired down", "Swapouts")]
    now = level()
    require(abs(now[0] / page - said[0]) < 20_000 and now[1] == said[1], f"The counters of vm_stat: {now} {said}")
    return level


class Sampler(threading.Thread):
    """The wired memory every 0.2 s, with its times, so that each value has its place in the request."""

    def __init__(self, level):
        super().__init__(daemon=True)
        self.level, self.rows, self.done = level, [], threading.Event()

    def run(self):
        while not self.done.wait(0.2):
            self.rows.append([clock(), *self.level()])


# Processes ------------------------------------------------------------------

def serve(command, folder, visits):
    """Run one process until it has answered `visits` requests."""
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "HOME", "LANG") if k in os.environ}
    out = folder / "stdout.jsonl"
    with (folder / "job.json").open("rb") as given, out.open("wb") as said, (folder / "stderr.txt").open("wb") as err:
        proc = subprocess.Popen(command, stdin=given, stdout=said, stderr=err, env=env, start_new_session=True)
        try:
            until = time.monotonic() + DEADLINE
            while proc.poll() is None and out.read_bytes().count(b"\n") < visits:
                require(time.monotonic() < until, folder.name + " passed its deadline")
                time.sleep(0.05)
            if visits == 2:
                proc.wait(timeout=60)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    rows = out.read_bytes().split(b"\n")[:visits]
    require(len(rows) == visits and all(rows), f"{folder.name} ended with {proc.returncode}: {(folder / 'stderr.txt').read_text()[-800:]}")
    out.write_bytes(b"".join(row + b"\n" for row in rows))


def room(work, case):
    """Wait until the model, its lanes, the head and the scratch of a prompt fit."""
    need = 9527501120 + case.lanes * (case.capacity * 32768 + 52690944) + EXTRA_BYTES
    until = time.monotonic() + 900
    while need > (free := capabilities()["available"]):
        require(time.monotonic() < until, f"{case.name} needs {need} bytes and {free} are free")
        time.sleep(5)


def once(work, bed, level, base, iteration, case, arm, attempt, series="runs"):
    name = f"{iteration}-{case.name}-{arm}-{attempt}"
    folder = work / series / name
    folder.mkdir(parents=True)
    command, request = job(work, case, arm)
    write(folder / "job.json", request)
    room(work, case)
    (work / "conditions" / series).mkdir(parents=True, exist_ok=True)
    label = f"{series}/{name}"
    bed.before(label)
    time.sleep(2)
    idle = sorted(level() for _ in range(5))[2]
    host = [snapshot(base)]
    sampler = Sampler(level)
    sampler.start()
    try:
        with bed.during(label):
            serve(command, folder, case.visits(arm))
    finally:
        sampler.done.set()
        sampler.join()
    host.append(snapshot(base))
    write(folder / "wired.json", dict(idle=idle, rows=sampler.rows))
    write(folder / "host.json", host)
    write(folder / "record.json", dict(at=utc(), round=iteration, case=case.name, arm=arm, attempt=attempt, rule=exclusion(*host)))
    found = observe(work, folder)
    one = found["visits"][0]
    print(utc(), name, "accepted" if found["accepted"] else "REFUSED", found["reasons"], f"request {one['total_ns'] / 1e9:.2f} s,",
          f"generation {one['generation_tps']:.1f} tokens/s, wired prompt {one['prompt_peak'] / 2**30:.2f}, reply {one['reply_held'] / 2**30:.2f}",
          f"to {one['reply_peak'] / 2**30:.2f} GiB, swapped {found['swapped_pages']} pages, first difference {[v['parts_at'] for v in found['visits']]}", flush=True)
    wrong = [p for v in found["visits"] for p in v["parts_at"] if p is not None]
    require(case.group not in EXACT or not wrong, name + " differs from the stock reference. Tell the coordinator")
    return found["accepted"]


def finished(work, iteration, case, arm):
    """The attempts of one point and whether one of them counts."""
    done = []
    for folder in sorted((work / "runs").glob(f"{iteration}-{case.name}-{arm}-[0-9]")):
        if (folder / "record.json").is_file():
            done.append(observe(work, folder)["accepted"])
        else:
            shutil.rmtree(folder)
    return done


def measure(work, plan, series="runs"):
    level = reader()
    with (work / ".machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(work)
        base = clock(), time.time_ns()
        with steady.Testbed(work / "conditions", settle=SETTLE) as bed:
            for number, (iteration, case, arm) in enumerate(plan, 1):
                done = finished(work, iteration, case, arm) if series == "runs" else []
                while not any(done) and len(done) < TRIES:
                    if (work / "stop").exists():
                        return print(utc(), "Stopped before the next process.", flush=True)
                    require(shutil.disk_usage(work).free > LEAVE_DISK, "Free disk for the records")
                    print(f"{number} of {len(plan)}", end=" ", flush=True)
                    done.append(once(work, bed, level, base, iteration, case, arm, len(done) + 1, series))
                require(any(done), f"{case.name} {arm} was refused {TRIES} times. Look at the Mac before going on")
    print(utc(), "DONE", series, flush=True)


PILOT = (("sweep-code-10000-x1", LWIE), ("sweep-code-10000-x1", LWIE_MTP), ("sweep-code-10000-x1", DEFAULT),
         ("scale-code-10000-x2", LWIE_MTP), ("prose-prose-10000-x2", STOCK + "-mtp"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("build", "pilot", "measure"))
    cli.add_argument("--revision")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--head", type=Path)
    args = cli.parse_args()
    root = args.work.resolve()
    if args.action == "build":
        build(root, args.revision, args.model, args.head)
    elif args.action == "pilot":
        shutil.rmtree(root / "pilot", ignore_errors=True)
        measure(root, [(0, FOUND[name], arm) for name, arm in PILOT], "pilot")
    else:
        measure(root, schedule())

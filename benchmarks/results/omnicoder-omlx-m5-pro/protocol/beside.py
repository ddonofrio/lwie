"""Measure oMLX and LWIE at the points of one request, one process at a time, on the same testbed.

  beside.py WORK prepare --series SERIES_WORK --omlx VENV_BIN --plain FOLDER --mtp FOLDER
  beside.py WORK build       the runner of LWIE that answers the short request first
  beside.py WORK pilot
  beside.py WORK measure     resumes; a file WORK/stop ends it before the next process

SERIES_WORK is the work folder of omnicoder-m5-pro-v5, which holds the prompts, the replies and the build of LWIE.
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

HERE = Path(__file__).resolve().parent
V5 = HERE.parents[1] / "omnicoder-m5-pro-v5"
sys.path.append(str(V5 / "protocol"))

import battery  # noqa: E402
from cases import DEFAULT, FOUND, LWIE, OUTPUT, ROUNDS, TRIES  # noqa: E402
from tools import steady  # noqa: E402
from tools.metrics import require  # noqa: E402
from tools.runner import clock, snapshot  # noqa: E402
from tools.validate import digest, lines, read, utc, write  # noqa: E402

OMLX, OMLX_MTP, WIDE, WIDE_MTP = "omlx", "omlx-mtp", "omlx-wide", "omlx-wide-mtp"
ARMS = (OMLX, OMLX_MTP, WIDE, WIDE_MTP)
# LWIE answers the same short request as oMLX before its timed one.
WARM = "-warm"
CASES = [c for c in FOUND.values() if c.single]
# From these lengths on oMLX's usual memory limit slowed it, so the raised one runs too.
RAISED = {WIDE: 90_000, WIDE_MTP: 60_000}
PORT = 8123
KEEP = ("Prefill throttled", "Prefill above", "Memory guard tier", "MTP[1]", "Completion:", "native", "Fallback", "fallback",
        "ERROR", "abort", "Abort", "exceed", "hard limit")


def arms(case):
    """The arms with both rounds. Texts run with MTP only."""
    if case.group == "text":
        return OMLX_MTP, DEFAULT
    return (OMLX, OMLX_MTP, *(arm for arm in RAISED if case.tokens >= RAISED[arm]), LWIE, DEFAULT)


def schedule():
    out = []
    for i in range(1, ROUNDS + 1):
        for index, case in enumerate(CASES):
            turned = arms(case)[index % len(arms(case)):] + arms(case)[:index % len(arms(case))]
            out += [(i, case, arm) for arm in (turned if i % 2 else turned[::-1])]
    return [(i, case, arm if arm in ARMS else arm + WARM) for i, case, arm in out]


def prepare(work, series, omlx, plain, mtp):
    """Write the prompts as text and the digests of everything that a process reads."""
    from tokenizers import Tokenizer
    work.mkdir(parents=True, exist_ok=True)
    (work / "prompts").mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_file(str(plain / "tokenizer.json"))
    counts = {}
    for case in CASES:
        (tokens, reply), = battery.lanes_of(series, case)
        ids = read(series / tokens)
        text = tokenizer.decode(ids, skip_special_tokens=False)
        (work / "prompts" / f"{case.name}.txt").write_text(text)
        want = reply and tokenizer.decode(read(series / reply)["ids"], skip_special_tokens=True)
        write(work / "prompts" / f"{case.name}.json", dict(tokens=len(ids), read_by_omlx=len(tokenizer.encode(text).ids), reply=want))
        counts[case.name] = [len(ids), len(tokenizer.encode(text).ids)]
    version = subprocess.check_output([str(omlx / "python"), "-c", "import omlx._version as v; print(v.__version__)"], text=True).strip()
    native = subprocess.check_output([str(omlx / "python"), "-c", "from omlx.custom_kernels import native_kernel_status as s; print(s())"], text=True).strip()
    write(work / "setup.json", dict(
        series=str(series), omlx=str(omlx), plain=str(plain), mtp=str(mtp), version=version, native=native, prompts=counts,
        packages=[p for p in subprocess.check_output([str(omlx / "python"), "-m", "pip", "list", "--format=freeze"], text=True).split()
                  if p.lower().startswith(("mlx", "transformers", "tokenizers"))],
        weights={f"{who}/{p.name}": digest(p) for who, folder in (("plain", plain), ("mtp", mtp)) for p in sorted(folder.iterdir())},
        rule={name: digest(battery.HOME / "tools" / name) for name in ("steady.py", "steady.c")}))
    print("prepared", version, native, counts)


# "Write a short poem about the sea." and the pause that `ask` leaves before the timed request
POEM = """    let poem: &[u32] = &[7734, 264, 2716, 31708, 883, 279, 9117, 13];
    let (mut said, asked) = (0, now());
    engine.run(&json!({"overrides":{"max_tokens":64}}), poem, &mut |_, _| { said += 1; true })?;
    let answered = now();
    std::thread::sleep(std::time::Duration::from_millis(9));
    eprintln!("untimed request: {said} tokens, asked_ns={asked} answered_ns={answered} go_ns={}", now());
"""


def build(work):
    """Add the short request to the runner of the series' commit, in a folder of its own."""
    series = Path(read(work / "setup.json")["series"])
    commit = read(series / "builds.json")["commit"]
    tree, target, loop = series / "src/engine" / commit, work / "target", "    for reset in [false, true] {\n"
    source = tree / "sdk/examples/benchmark.rs"
    text = source.read_text()
    require(text.count(loop) == 1, "The place of the short request")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LWIE_")} | {"CARGO_TARGET_DIR": str(target)}
    try:
        source.write_text(text.replace(loop, POEM + loop))
        subprocess.run(["cargo", "build", "--locked", "--release", "-p", "lwie-module-qwen35", "-p", "lwie", "--example", "benchmark", "--lib"], cwd=tree, env=env, check=True)
        (work / "bin").mkdir(exist_ok=True)
        for file in ("examples/benchmark", "liblwie_module_qwen35.dylib"):
            shutil.copy2(target / "release" / file, work / "bin")
    finally:
        source.write_text(text)
        shutil.rmtree(target, ignore_errors=True)


def job(work, setup, case, arm):
    """The command and the request of one process of LWIE."""
    command, request = battery.job(Path(setup["series"]), case, arm.removesuffix(WARM))
    if arm.endswith(WARM):
        command, request = [str(work / "bin/benchmark")], dict(request, libraries=[str(work / "bin/liblwie_module_qwen35.dylib")])
    return command, request


def ask(text, output):
    """One streamed completion, with the times of its client."""
    base = f"http://127.0.0.1:{PORT}/v1"
    model = json.load(urllib.request.urlopen(base + "/models"))["data"][0]["id"]
    body = json.dumps(dict(model=model, prompt=text, max_tokens=output, temperature=0, repetition_penalty=1.0, presence_penalty=0.0,
                           ignore_eos=True, stream=True, stream_options=dict(include_usage=True))).encode()
    request = urllib.request.Request(base + "/completions", body, {"Content-Type": "application/json"})
    arrival, first, last, usage, said, reason = clock(), None, None, None, [], None
    try:
        for line in urllib.request.urlopen(request, timeout=battery.DEADLINE):
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                reason = choice.get("finish_reason") or reason
                if choice.get("text"):
                    last = clock()
                    first = first or last
                    said.append(choice["text"])
    except (OSError, HTTPException) as failure:
        reason, usage = "error", None
        print(f"[{type(failure).__name__}: {failure}]", end=" ", flush=True)
    return dict(arrival_ns=arrival, first_token_ns=first, last_token_ns=last, delivery_end_ns=clock(), usage=usage, reason=reason, text="".join(said))


def serve(setup, folder, case, arm):
    """Start oMLX with a new home, warm it up, send one request and stop it."""
    home = folder / "home"
    home.mkdir()
    models = folder / "models"
    models.mkdir()
    mtp = arm.endswith("-mtp")
    weights = Path(setup["mtp" if mtp else "plain"])
    (models / weights.name).symlink_to(weights)
    if mtp:
        write(home / "model_settings.json", dict(version=4, models={weights.name: dict(mtp_enabled=True)}))
    command = [setup["omlx"] + "/omlx", "serve", "--model-dir", str(models), "--host", "127.0.0.1", "--port", str(PORT), "--no-cache",
               "--max-concurrent-requests", "1", "--base-path", str(home), *(["--memory-guard", "aggressive"] if "wide" in arm else [])]
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "HOME", "LANG") if k in os.environ}
    log = folder / "server.log"
    with log.open("wb") as said:
        proc = subprocess.Popen(command, stdout=said, stderr=said, env=env, start_new_session=True)
        try:
            until = time.monotonic() + 180
            while True:
                try:
                    if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2))["data"]:
                        break
                except OSError:
                    pass
                require(proc.poll() is None and time.monotonic() < until, folder.name + " did not start")
                time.sleep(0.5)
            warm = ask("Write a short poem about the sea.", 64)
            found = ask((folder.parents[1] / "prompts" / f"{case.name}.txt").read_text(), OUTPUT)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    write(folder / "reply.json", dict(warm=warm, found=found))
    kept = [x.replace(str(Path.home()), "~") for x in log.read_text(errors="replace").splitlines() if any(k in x for k in KEEP)]
    (folder / "server.txt").write_text("\n".join(kept) + "\n")
    log.unlink()
    shutil.rmtree(home)
    shutil.rmtree(models)


def request_of(folder, arm):
    """The one timed request of a process, in one form for both engines."""
    if arm.startswith("omlx"):
        found = read(folder / "reply.json")["found"]
        if found["reason"] == "error" or not found["usage"]:
            # oMLX gave the request up. The client's times stand, and no rate or whole request comes from them.
            return dict(found, finished=False, output=None, input=None, cached=0)
        used = found["usage"]
        cached = (used.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return dict(found, finished=True, output=used["completion_tokens"], input=used["prompt_tokens"], cached=cached)
    row, = lines(folder / "stdout.jsonl")
    one, = row["requests"]
    said = bytes.fromhex(row["outputs"][0]["bytes_hex"]).decode(errors="replace")
    return dict(one, finished=True, output=one["actual_output"], input=one["actual_input"], cached=one["cache_hits"], text=said)


def observe(work, folder):
    record = read(folder / "record.json")
    case = FOUND[record["case"]]
    label = f"{folder.parent.name}/{folder.name}"
    one = request_of(folder, record["arm"])
    whole = one["finished"]
    require(not whole or one["output"] == OUTPUT and not one["cached"], "A whole reply to an uncached prompt in " + folder.name)
    wired, before = read(folder / "wired.json"), read(work / "conditions" / f"{label}.before.json")
    verdict = steady.judge(list(lines(work / "conditions" / f"{label}.samples.jsonl")), [(one["arrival_ns"], one["delivery_end_ns"])])
    generation = one["last_token_ns"] - one["first_token_ns"] if whole else None
    want = read(work / "prompts" / f"{case.name}.json")["reply"]
    said = one["text"]
    guard = [x for x in (folder / "server.txt").read_text().splitlines()] if (folder / "server.txt").exists() else []
    return dict(
        record, reasons=([record["rule"]] if record["rule"] else []) + verdict["reasons"], accepted=not record["rule"] and not verdict["reasons"],
        start_c=before["gpu_c"], verdict={k: verdict[k] for k in ("mhz", "clock_share", "gpu_c_max", "rpm_min") if k in verdict},
        finished=whole, given_up_ns=None if whole else one["delivery_end_ns"] - one["arrival_ns"],
        input=one["input"], total_ns=one["delivery_end_ns"] - one["arrival_ns"] if whole else None,
        ttft_ns=one["first_token_ns"] - one["arrival_ns"] if one["first_token_ns"] else None,
        generation_ns=generation, generation_tps=1e9 * (OUTPUT - 1) / generation if whole else None, **(battery_held(wired, one) if one["first_token_ns"] else dict(prompt_peak=None, reply_peak=None)),
        same_reply=None if said is None or want is None else bool(want.strip().startswith(said.strip()) or said.strip().startswith(want.strip())),
        text=said, swapped_pages=wired["rows"][-1][2] - wired["idle"][1],
        slowed=sum("Prefill throttled" in x for x in guard), above=sum("Prefill above" in x for x in guard),
        drafts=next((x.split("INFO - ", 1)[-1] for x in guard[::-1] if "MTP[1]" in x), None))


def battery_held(wired, one):
    from results import held
    return held(wired, [one])


def once(work, setup, bed, level, base, iteration, case, arm, attempt, series):
    name = f"{iteration}-{case.name}-{arm}-{attempt}"
    folder = work / series / name
    folder.mkdir(parents=True)
    battery.room(work, case)
    (work / "conditions" / series).mkdir(parents=True, exist_ok=True)
    label = f"{series}/{name}"
    bed.before(label)
    time.sleep(2)
    idle = sorted(level() for _ in range(5))[2]
    host, sampler = [snapshot(base)], battery.Sampler(level)
    sampler.start()
    try:
        with bed.during(label):
            if arm.startswith("omlx"):
                serve(setup, folder, case, arm)
            else:
                command, request = job(work, setup, case, arm)
                write(folder / "job.json", request)
                battery.serve(command, folder, 1)
    finally:
        sampler.done.set()
        sampler.join()
    host.append(snapshot(base))
    write(folder / "wired.json", dict(idle=idle, rows=sampler.rows))
    write(folder / "host.json", host)
    write(folder / "record.json", dict(at=utc(), round=iteration, case=case.name, arm=arm, attempt=attempt, rule=battery.exclusion(*host)))
    found = observe(work, folder)
    if not found["finished"]:
        print(utc(), name, "accepted" if found["accepted"] else "REFUSED", found["reasons"], f"UNFINISHED: the engine gave up after {found['given_up_ns'] / 1e9:.2f} s", flush=True)
        return found["accepted"]
    print(utc(), name, "accepted" if found["accepted"] else "REFUSED", found["reasons"], f"first token {found['ttft_ns'] / 1e9:.2f} s,",
          f"request {found['total_ns'] / 1e9:.2f} s, generation {found['generation_tps']:.1f} tokens/s, wired {found['prompt_peak'] / 2**30:.2f} and {found['reply_peak'] / 2**30:.2f} GiB,",
          f"guard {found['slowed']}/{found['above']}, same reply {found['same_reply']}", flush=True)
    return found["accepted"]


def measure(work, plan, series="runs"):
    setup, level = read(work / "setup.json"), battery.reader()
    with (work / ".machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(setup["rule"] == {n: digest(battery.HOME / "tools" / n) for n in setup["rule"]}, "One measuring rule")
        base = clock(), time.time_ns()
        with steady.Testbed(work / "conditions", settle=battery.SETTLE) as bed:
            for number, (iteration, case, arm) in enumerate(plan, 1):
                done = []
                for folder in sorted((work / series).glob(f"{iteration}-{case.name}-{arm}-[0-9]")):
                    if (folder / "record.json").is_file():
                        done.append(observe(work, folder)["accepted"])
                    else:
                        shutil.rmtree(folder)
                while not any(done) and len(done) < TRIES:
                    if (work / "stop").exists():
                        return print(utc(), "Stopped before the next process.", flush=True)
                    require(shutil.disk_usage(work).free > 2 * 1024**3, "Free disk for the records")
                    print(f"{number} of {len(plan)}", end=" ", flush=True)
                    done.append(once(work, setup, bed, level, base, iteration, case, arm, len(done) + 1, series))
                require(any(done), f"{case.name} {arm} was refused {TRIES} times")
    print(utc(), "DONE", series, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("prepare", "build", "pilot", "measure"))
    for name in ("series", "omlx", "plain", "mtp"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    root = args.work.resolve()
    if args.action == "prepare":
        prepare(root, *(p.absolute() for p in (args.series, args.omlx, args.plain, args.mtp)))
    elif args.action == "build":
        build(root)
    elif args.action == "pilot":
        shutil.rmtree(root / "pilot", ignore_errors=True)
        measure(root, [(0, FOUND["sweep-code-10000-x1"], arm) for arm in (OMLX, WIDE_MTP, DEFAULT + WARM)], "pilot")
    else:
        measure(root, schedule())

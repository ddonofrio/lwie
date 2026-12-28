"""Issue 232: requests of 10K together, LWIE beside llama.cpp.

  export V4=<checkout of PR 222>  WORK=/private/var/tmp/lwie-v4.heVr9bPl  OURS=<checkout of claude/project-thread-rz85hu>
  python beside.py build OUT      compiles the driver from the HEAD of OURS. No measurement, a few minutes
  python beside.py answers OUT    one process of the matrix arm: are the 8 x 1,024 tokens those of the reference?
  python beside.py default OUT    the same with the engine's own choice: "joint" has to say "matrix": true
  python beside.py run OUT        matrix, llama, exact, exact, llama, matrix: about 2.2 minutes each
  python beside.py run-mtp OUT    the same with MTP on, for issue 224: OURS is then the branch `wide` of issue-224/wide.bundle

Every process runs its first visit only and compares every token with the stored reference. OUT must be
under /private/var/tmp. A process that the testbed refuses runs again, once at most.
"""
import hashlib, json, os, shutil, signal, subprocess, sys
from pathlib import Path

V4, WORK, OURS = (Path(os.environ[k]).resolve() for k in ("V4", "WORK", "OURS"))
SERIES = V4 / "benchmarks/results/omnicoder-m5-pro-v4"
sys.path[:0] = [str(SERIES / "protocol")]
from study import STOCK, stock_builds  # noqa: E402
from joint import lanes_of  # noqa: E402
from preflight import CONFIG, GEN  # noqa: E402
from run import capacity_of, published, room  # noqa: E402
from tools import steady  # noqa: E402
from tools.validate import digest, read  # noqa: E402

# REQUESTS=4 runs that many together, and ARMS=matrix,exact,exact,matrix takes the place of the order below.
REQUESTS = int(os.environ.get("REQUESTS", 8))
ORDER = os.environ["ARMS"].split(",") if "ARMS" in os.environ else ["matrix", STOCK, "exact", "exact", STOCK, "matrix"]


def build(out):
    commit = subprocess.check_output(["git", "-C", str(OURS), "rev-parse", "HEAD"], text=True).strip()
    tree = out / "src" / commit
    tree.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(OURS), "archive", commit], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-xf", "-", "-C", str(tree)], input=archive, check=True)
    subprocess.run([sys.executable, "-B", str(SERIES / "parallel/install.py"), str(tree)], check=True)
    # The driver says which products the engine runs, where the engine can tell.
    driver = tree / "modules/apple-m5-pro/qwen3.5/plugin/src/parallel.rs"
    if "pub fn matrix_products(" in (tree / "modules/apple-m5-pro/qwen3.5/compute/src/sequences.rs").read_text():
        text, mark = driver.read_text(), "            lanes.push(lane);\n"
        assert text.count(mark) == 1
        driver.write_text(text.replace(mark, '            lane["joint"]["matrix"] = json!(self.model.matrix_products());\n' + mark))
        # The client copies the field only with MTP.
        client = tree / "sdk/examples/benchmark.rs"
        text, mark = client.read_text(), '    if mtp {\n        request["mtp_steps"]'
        assert text.count(mark) == 1
        client.write_text(text.replace(mark, '    request["joint"] = stats["joint"].clone();\n' + mark))
    env = {k: v for k, v in os.environ.items() if not k.startswith("LWIE_")} | {"CARGO_TARGET_DIR": str(out / "target")}
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "lwie-module-qwen35/bench-mtp",
                    "-p", "lwie-module-qwen35", "-p", "lwie", "--example", "benchmark", "--lib"], cwd=tree, env=env, check=True)
    (out / "driver").mkdir()
    for file in ("examples/benchmark", "liblwie_module_qwen35.dylib"):
        shutil.copy2(out / "target/release" / file, out / "driver")
    (out / "driver.json").write_text(json.dumps({"commit": commit, "library": digest(out / "driver/liblwie_module_qwen35.dylib")}))


def first_visit(command, job, folder):
    """The first visit's record. The process ends there, before the second."""
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "HOME", "LANG") if k in os.environ}
    with (folder / "stderr.txt").open("wb") as err:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env, start_new_session=True)
        try:
            proc.stdin.write(json.dumps(job).encode())
            proc.stdin.close()
            line = proc.stdout.readline()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    if not line:
        raise SystemExit(f"{folder.name} gave no result: {(folder / 'stderr.txt').read_text()[-800:]}")
    (folder / "first.json").write_bytes(line)
    return json.loads(line)


def once(out, bed, name, arm):
    mtp = arm.endswith("-mtp")
    folder = out / name
    folder.mkdir(parents=True)
    case, source = lanes_of(WORK, "scale", REQUESTS)
    if arm.startswith(STOCK):
        engine = stock_builds(published("scale"))[arm]
        command, libraries, options = engine["command"], [p["path"] for p in engine["libraries"]], engine["options"]
    else:
        # The arm `default` leaves the choice to the engine.
        command = [str(out / "driver/benchmark")]
        # default16 is the engine's own choice with passes of at most sixteen columns.
        if arm.startswith("default16"):
            command = ["/usr/bin/env", "LWIE_SPEC_COLUMNS=16", *command]
        elif not arm.startswith("default"):
            command = ["/usr/bin/env", f"LWIE_SPEC_MATRIX={int(arm.startswith('matrix'))}", *command]
        libraries, options = [str(out / "driver/liblwie_module_qwen35.dylib")], {}
    head = WORK / "heads/head.gguf"
    draft = engine["draft_model"] if arm.startswith(STOCK) else dict(path=str(head), sha256=digest(head))
    job = dict(model=read(WORK / "builds.json")["models"]["plain"]["path"],
               input_files=[str(source / lane["tokens"]["path"]) for lane in case["lanes"]], libraries=libraries,
               configuration=CONFIG, generation=GEN, options=options, explicit=False, decoding="greedy", concurrency=REQUESTS,
               context_capacity=capacity_of("scale"), input_tokens=case["input_tokens"], output_tokens=1024, mtp=mtp,
               draft_depth=4 if mtp else 0, draft_model=draft if mtp else None)
    room(WORK, "scale", REQUESTS)
    bed.before(name)
    with bed.during(name) as run:
        row = first_visit(command, job, folder)
    found = run.verdict([(row["batch_start_ns"], row["batch_end_ns"])])
    wanted = [read(source / lane["reference"]["path"]) for lane in case["lanes"]]
    # The first token that leaves the reference, for each request. None: all 1,024 are the same.
    apart = [next((i for i, (a, b) in enumerate(zip(got["ids"], want["ids"])) if a != b), None)
             for got, want in zip(row["outputs"], wanted, strict=True)]
    asked = row["requests"]
    span = (max(r["last_token_ns"] for r in asked) - min(r["first_token_ns"] for r in asked)) / 1e9
    record = dict(name=name, arm=arm, requests=REQUESTS, accepted=found["accepted"], reasons=found["reasons"], joint=[r.get("joint") for r in asked], gpu_c_max=found.get("gpu_c_max"),
                  request_s=(row["batch_end_ns"] - row["batch_start_ns"]) / 1e9, tokens_s=REQUESTS * 1023 / span,
                  step_ms=span / 1023 * 1e3, same=[a is None for a in apart], first_apart=apart,
                  outputs=hashlib.sha256(json.dumps([o["ids"] for o in row["outputs"]]).encode()).hexdigest())
    with (out / "beside.jsonl").open("a") as file:
        file.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    return found["accepted"]


def main(action, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if action == "build":
        return build(out)
    arms = {"answers": [("answers", "matrix")], "default": [("default", "default")], "run": [(f"{i}-{arm}", arm) for i, arm in enumerate(ORDER, 1)],
            "run-mtp": [(f"{i}-{arm}-mtp", f"{arm}-mtp") for i, arm in enumerate(ORDER, 1)]}[action]
    with steady.Testbed(out / "conditions") as bed:
        for name, arm in arms:
            for attempt in range(1, 3):
                if once(out, bed, f"{name}-{attempt}", arm):
                    break


main(*sys.argv[1:])

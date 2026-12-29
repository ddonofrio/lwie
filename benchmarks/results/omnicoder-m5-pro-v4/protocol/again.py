"""Measure one, two, four and eight requests of 10K again with a later LWIE revision, with MTP off and on.

Each process serves two visits. LWIE has two processes for each point, in mirrored order. One process of
llama.cpp for each MTP setting ties each session to the values of the main schedule. The first session ran
eight requests and the second one the other widths, with the same build.
"""

import argparse
import fcntl
import os
import shutil
import subprocess
import time
from pathlib import Path

from study import CANDIDATE, SERIES, STOCK
import conditions
import joint
from run import published, stock_builds
from tools.metrics import require
from tools.runner import clock
from tools.validate import digest, read, write

NAME = "again"
MTP = CANDIDATE + "-mtp"
SESSIONS = (
    {1: [(8, STOCK), (8, CANDIDATE), (8, MTP)], 2: [(8, MTP), (8, CANDIDATE), (8, STOCK + "-mtp")]},
    {1: [(2, STOCK), (1, CANDIDATE), (2, CANDIDATE), (4, CANDIDATE), (4, MTP), (2, MTP), (1, MTP)],
     2: [(1, MTP), (2, MTP), (4, MTP), (4, CANDIDATE), (2, CANDIDATE), (1, CANDIDATE), (2, STOCK + "-mtp")]},
)
# Sessions from this width on use the matrix units.
MATRIX_FROM = 5


def build(work, revision):
    """Build the joint driver of the revision. It also says which weight products the engine runs."""
    git = ["git", "-C", str(SERIES.parents[2])]
    commit = subprocess.check_output([*git, "rev-parse", revision], text=True).strip()
    tree = work / "again-src" / commit
    tree.mkdir(parents=True)
    archive = subprocess.run([*git, "archive", "--format=tar", commit], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-xf", "-", "-C", str(tree)], input=archive, check=True)
    log = subprocess.run([os.sys.executable, "-B", str(SERIES / "parallel/install.py"), str(tree)],
                         capture_output=True, check=True, text=True).stdout
    for path, mark, line in (
            ("modules/apple-m5-pro/qwen3.5/plugin/src/parallel.rs", "            lanes.push(lane);\n",
             '            lane["joint"]["matrix"] = json!(self.model.matrix_products());\n'),
            # The client copies the field only with MTP.
            ("sdk/examples/benchmark.rs", '    if mtp {\n        request["mtp_steps"]',
             '    request["joint"] = stats["joint"].clone();\n')):
        text = (tree / path).read_text()
        require(text.count(mark) == 1, path)
        (tree / path).write_text(text.replace(mark, line + mark))
    env = {k: v for k, v in os.environ.items() if not k.startswith("LWIE_")}
    env["CARGO_TARGET_DIR"] = str(work / "target/again")
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "lwie-module-qwen35/bench-mtp",
                    "-p", "lwie-module-qwen35", "-p", "lwie", "--example", "benchmark", "--lib"],
                   cwd=tree, env=env, check=True)
    folder = work / "current/again"
    folder.mkdir()
    for file in ("examples/benchmark", "liblwie_module_qwen35.dylib"):
        shutil.copy2(work / "target/again/release" / file, folder)
    version = next(x for x in (tree / "Cargo.toml").read_text().splitlines() if x.startswith("version")).split('"')[1]
    write(work / "again-build.json", dict(
        version=version, commit=commit, revision_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(
            subprocess.check_output([*git, "log", "-1", "--format=%ct", commit], text=True)))), instrument=log.splitlines(),
        binary=digest(folder / "benchmark"), library=digest(folder / "liblwie_module_qwen35.dylib")))
    print(version, commit)


def engine_of(work, built, arm):
    if arm.startswith(STOCK):
        return stock_builds(published("scale"))[arm]
    folder, head = work / "current/again", work / "heads/head.gguf"
    require(digest(folder / "benchmark") == built["binary"] and
            digest(folder / "liblwie_module_qwen35.dylib") == built["library"], "The built driver")
    return dict(command=[str(folder / "benchmark")], options={},
                libraries=[dict(path=str(folder / "liblwie_module_qwen35.dylib"))],
                draft_model=dict(path=str(head), sha256=digest(head)))


def measure(work):
    built = read(work / "again-build.json")
    rule = conditions.rule()
    with (work / "experiments/.machine.lock").open("a") as machine:
        fcntl.flock(machine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base = clock(), time.time_ns()
        with conditions.tool(work) as bed:
            for iteration, width, arm in [(i, *point) for session in SESSIONS for i, points in session.items() for point in points]:
                found = lambda: [read(p) for p in sorted(
                    (work / NAME).glob(joint.name_of(iteration, "scale", width, arm) + "-[0-9]/record.json"))]
                ours = not arm.startswith(STOCK)
                while len(done := found()) < joint.TRIES and not any(r["accepted"] for r in done):
                    if (work / "stop").exists():
                        return print("Stopped before the next process.", flush=True)
                    note = dict(rule_sha256=rule) | (dict(version=built["version"], commit=built["commit"]) if ours else {})
                    joint.once(work, bed, base, (iteration, "scale", width, arm, len(done) + 1), NAME,
                               engine_of(work, built, arm), note)
                    last = found()[-1]
                    for v in last["visits"].values():
                        require(all(v["same"]), "Outputs differ from the stock reference: tell the coordinator")
                        require(not ours or all(r["joint"]["matrix"] == (width >= MATRIX_FROM) for r in v["requests"]), "Products in the matrix units")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("action", choices=("build", "measure", "export"))
    cli.add_argument("--revision", default="origin/main")
    cli.add_argument("--to", type=Path, help="Folder of the exported evidence")
    args = cli.parse_args()
    root = args.work.resolve()
    if args.action == "build":
        build(root, args.revision)
    elif args.action == "export":
        joint.export(root, args.to, NAME, "again-build.json")
    else:
        measure(root)

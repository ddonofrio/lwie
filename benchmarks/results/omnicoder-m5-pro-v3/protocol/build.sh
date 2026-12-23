#!/bin/sh
# Build every binary of the study in WORK and record its identity. Run from the LWIE checkout.
# CURRENT is the full revision under test. MODEL and HEADFILE are the GGUF files of the
# v0.0.1 study, on the same APFS volume as WORK.
set -eu
: "${WORK:?Empty folder}" "${CURRENT:?Full SHA of the version under test}" "${BENCHPY:?Benchmark Python}"
: "${MODEL:?Target GGUF}" "${HEADFILE:?Standalone prediction head}"
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=$(cd "$HERE/../../omnicoder-m5-pro-v2" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
WORK=$(cd "$WORK" && pwd)
PAST=a8eb13d0255e0100f3be0251149dcc1d5dc3f376
test -z "$(ls -A "$WORK")"
# The manifests keep absolute paths, and the release refuses paths of a home folder.
case "$WORK" in /Users/*|/home/*) echo "Choose WORK outside the home folders" >&2; exit 1;; esac
test "$(git -C "$REPO" rev-parse "$CURRENT^{commit}")" = "$CURRENT"
test -f "$HERE/../parallel/install.py" || { echo "Port the parallel instrument to $CURRENT first" >&2; exit 1; }
unset CARGO_TARGET_DIR LWIE_FIRST_PROJECTION_CACHE LWIE_PAIRED_SAMPLING || true
export LWIE_SRC="$REPO"

keep() { # SOURCE_TREE TARGET_DIR DESTINATION
  mkdir -p "$WORK/$3"
  cp "$2/release/examples/benchmark" "$2/release/liblwie_module_qwen35.dylib" "$WORK/$3/"
}
engine() { # NAME REVISION INSTALLER
  tree="$WORK/src/$2"
  mkdir -p "$tree"
  git -C "$REPO" archive "$2" | tar -xf - -C "$tree"
  for kind in plain mtp; do
    features=
    if [ "$kind" = mtp ]; then features="--features lwie-module-qwen35/bench-mtp"; fi
    # shellcheck disable=SC2086
    ( cd "$tree" && CARGO_TARGET_DIR="$WORK/target/$1-$kind" cargo build --locked --release $features \
        -p lwie-module-qwen35 -p lwie --example benchmark --lib )
    keep "$tree" "$WORK/target/$1-$kind" "$1/$kind"
  done
  "$BENCHPY" -B "$3" "$tree" > "$WORK/$1-instrument.sha256"
  ( cd "$tree" && CARGO_TARGET_DIR="$WORK/target/$1-parallel" cargo build --locked --release \
      --features lwie-module-qwen35/bench-mtp -p lwie-module-qwen35 -p lwie --example benchmark --lib )
  keep "$tree" "$WORK/target/$1-parallel" "$1/parallel"
}
engine past "$PAST" "$BASE/parallel/install.py"
engine current "$CURRENT" "$HERE/../parallel/install.py"

# The module looks for a head beside the model and behind links. APFS clones keep the plain
# folder free of one and take no extra space.
mkdir "$WORK/plain" "$WORK/served" "$WORK/heads"
cp -c "$MODEL" "$WORK/plain/model.gguf"
cp -c "$MODEL" "$WORK/served/model.gguf"
cp -c "$HEADFILE" "$WORK/served/nextn-only.gguf"
cp -c "$HEADFILE" "$WORK/heads/head.gguf"

"$BENCHPY" -B - "$REPO" "$PAST" "$CURRENT" "$WORK/revisions.json" <<'PY'
import json, platform, re, subprocess, sys
from datetime import datetime, timezone

repo, past, current, out = sys.argv[1:]


def run(*command):
    return subprocess.check_output(command, text=True).strip()


def when(rev):
    stamp = datetime.fromisoformat(run("git", "-C", repo, "show", "-s", "--format=%cI", rev))
    return stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def version(rev):
    return re.search(r'^version = "([^"]+)"', run("git", "-C", repo, "show", f"{rev}:Cargo.toml"), re.M)[1]


rust = run("rustc", "--version", "--verbose").splitlines()
llvm = next(line for line in rust if line.startswith("LLVM")).replace(" version:", "")
system = f"macOS {run('sw_vers', '-productVersion')} ({run('sw_vers', '-buildVersion')})"
facts = dict(
    past=dict(version="0.0.1", commit=past, revision_utc=when(past), compiler=f"{rust[0]}, {llvm}"),
    current=dict(version=version(current), commit=current, revision_utc=when(current),
                 compiler=f"{rust[0]}, {llvm}"),
    environment=dict(os=system, driver=f"Apple Metal ({run('sw_vers', '-buildVersion')})"),
    tools=dict(python=platform.python_version(), runner=run("git", "-C", repo, "rev-parse", "HEAD")),
)
json.dump(facts, open(out, "w"), indent=1)
PY
"$BENCHPY" -B "$HERE/run.py" "$WORK" pin

#!/bin/sh
# Use a clean, separate build while the benchmark machine lock is held.
set -eu
: "${WORK:?Frozen parent workspace}" "${PARALLEL_WORK:?Empty child workspace}" "${LLAMA:?Pinned stock source}" "${BENCHPY:?Benchmark Python}"
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(cd "$WORK" && pwd)
PARALLEL_WORK=$(cd "$PARALLEL_WORK" && pwd)
LLAMA=$(cd "$LLAMA" && pwd)
LWIE_SRC=$(cd "${LWIE_SRC:-$(git -C "$HERE" rev-parse --show-toplevel)}" && pwd)
export LWIE_SRC
unset CARGO_TARGET_DIR
TARGET=a8eb13d0255e0100f3be0251149dcc1d5dc3f376
test "$(git -C "$LLAMA" rev-parse HEAD)" = 7b923e60af99239b876f33c192b736623ab573cf
test -z "$(git -C "$LLAMA" status --porcelain --untracked-files=no)"
test -z "$(ls -A "$PARALLEL_WORK")"
test -f "$WORK/parent-cut.json" || { echo "Missing $WORK/parent-cut.json" >&2; exit 1; }
"$BENCHPY" -B - "$WORK/parent-cut.json" "$WORK/source/m5-omnicoder-v2.json" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    marker = json.loads(Path(sys.argv[1]).read_text())
    manifest = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
    cut_at = datetime.fromisoformat(marker["at"])
    if (marker["scope"] != "short-v1" or marker["manifest"] != manifest
            or type(marker["visits"]) is not int or marker["visits"] < 1
            or cut_at.utcoffset() != timedelta(0)):
        raise ValueError("Check the short-v1 scope, manifest hash, visit count and UTC date")
except (KeyError, OSError, TypeError, ValueError) as error:
    sys.exit(f"Invalid parent-cut.json: {error}")
PY
test -z "${LWIE_FIRST_PROJECTION_CACHE+x}"
test -z "${LWIE_PAIRED_SAMPLING+x}"
export PYTHONPATH="$LWIE_SRC:$LWIE_SRC/benchmarks:$HERE:$HERE/../protocol"
"$BENCHPY" -B -m unittest discover -s "$HERE" -p 'test_*.py'
"$BENCHPY" -B -m unittest discover -s "$HERE/stock"
ROOT="$PARALLEL_WORK/$TARGET"
mkdir "$ROOT" "$PARALLEL_WORK/draft"
git -C "$LWIE_SRC" archive "$TARGET" | tar -xf - -C "$ROOT"
"$BENCHPY" -B "$HERE/install.py" "$ROOT" > "$PARALLEL_WORK/instrumentation.sha256"
(
  cd "$ROOT"
  cargo test --locked --release --features lwie-module-qwen35/bench-mtp \
    -p lwie-module-qwen35 -p lwie --example benchmark --lib
  cargo build --locked --release --features lwie-module-qwen35/bench-mtp \
    -p lwie-module-qwen35 -p lwie --example benchmark --lib
)
(
  cd "$WORK"
  shasum -a 256 -c final-pins
)
cd "$PARALLEL_WORK"
for name in llama ggml ggml-base ggml-cpu ggml-blas ggml-metal llama-common; do
  cp -L "$WORK/draft/lib$name.1.dylib" draft/
  ln -s "lib$name.1.dylib" "draft/lib$name.dylib"
done
sh "$HERE/stock/build.sh" "$LLAMA" "$PARALLEL_WORK/draft" "$PARALLEL_WORK/draft/adapter"
ln -s "$WORK/model.gguf" model.gguf
ln -s "$WORK/draft/head.gguf" draft/head.gguf
ln -s "$WORK/draft/combined.gguf" draft/combined.gguf
shasum -a 256 draft/adapter draft/*.1.dylib \
  "$TARGET/target/release/examples/benchmark" "$TARGET/target/release/liblwie_module_qwen35.dylib" \
  model.gguf draft/head.gguf draft/combined.gguf > final-pins
cp "$WORK/source/m5-omnicoder-v2.json" parent.json
cp "$WORK/source/figures-v1.json" figures-v1.json
cp "$WORK/inputs.json" inputs.json
mkdir prompts
for size in 10000 50000; do
  for path in "$WORK/source/inputs"/code-$size-lane[1-8].json; do
    cp "$path" prompts/
  done
done
# Source tokens only. Each lower-capacity experiment produces its own references.
cp "$WORK/parent-cut.json" parent-cut.json

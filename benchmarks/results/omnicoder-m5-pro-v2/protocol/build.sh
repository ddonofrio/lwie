#!/bin/sh
# Build the isolated binaries for a new native run, from the LWIE checkout.
set -eu
: "$WORK" "$LLAMA" "$MODEL" "$HEADFILE" "$MERGED"
PROTO=$(cd "$(dirname "$0")" && pwd)
TARGET=a8eb13d0255e0100f3be0251149dcc1d5dc3f376
PRIOR=b2ce914ba8efe926723bb76070576975bec55ff0
CORPUS=7dca923cfb1d4f71e8897e10d3e1e8323409f3c5
REFERENCE=90e0a7e5fd2ea73707fb7364d315ad538c88de9c
test "$(git -C "$LLAMA" rev-parse HEAD)" = 7b923e60af99239b876f33c192b736623ab573cf
for path in "$MODEL" "$HEADFILE" "$MERGED"; do test -f "$path"; done
for rev in "$TARGET" "$PRIOR" "$CORPUS" "$REFERENCE"; do
  mkdir "$WORK/$rev"
  git archive "$rev" | tar -xf - -C "$WORK/$rev"
  ( cd "$WORK/$rev" && cargo build --locked --release \
    -p lwie-module-qwen35 -p lwie --example benchmark --lib )
done
( cd "$WORK/$TARGET" && CARGO_TARGET_DIR="$WORK/mtp" \
  cargo build --locked --release --features lwie-module-qwen35/bench-mtp \
    -p lwie-module-qwen35 -p lwie --example benchmark --lib )
cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_BLAS=ON -DGGML_METAL=ON \
  -DGGML_ACCELERATE=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build "$LLAMA/build" --config Release --target llama-common
mkdir "$WORK/stock" "$WORK/draft"
for lib in llama ggml ggml-base ggml-cpu ggml-blas ggml-metal llama-common; do
  for dest in stock draft; do
    if [ "$dest/$lib" = stock/llama-common ]; then continue; fi
    cp -L "$LLAMA/build/bin/lib$lib.1.dylib" "$WORK/$dest/"
    ln -s "lib$lib.1.dylib" "$WORK/$dest/lib$lib.dylib"
  done
done
"$WORK/$REFERENCE/benchmarks/adapters/build-llama.sh" "$LLAMA" "$WORK/stock" "$WORK/stock/adapter"
"$WORK/$TARGET/benchmarks/adapters/build-llama.sh" "$LLAMA" "$WORK/draft" "$WORK/draft/adapter"
ln -s "$MODEL" "$WORK/model.gguf"
ln -s "$HEADFILE" "$WORK/draft/head.gguf"
ln -s "$MERGED" "$WORK/draft/combined.gguf"
c++ -O3 -std=c++17 -I"$LLAMA/include" -I"$LLAMA/ggml/include" -I"$LLAMA/vendor" \
  "$PROTO/tokenize.cpp" -L"$WORK/stock" -Wl,-rpath,"$WORK/stock" -lllama -o "$WORK/tokenize"
pin_sdk() {
  shasum -a 256 "$1/examples/benchmark" "$1/liblwie_module_qwen35.dylib"
}
cd "$WORK"
{
  shasum -a 256 stock/adapter stock/*.1.dylib
  pin_sdk "$CORPUS/target/release"
  pin_sdk "$REFERENCE/target/release"
  shasum -a 256 model.gguf
} > pins
{
  shasum -a 256 draft/adapter draft/*.1.dylib
  pin_sdk "$TARGET/target/release"
  pin_sdk "$PRIOR/target/release"
  pin_sdk mtp/release
  shasum -a 256 model.gguf draft/head.gguf draft/combined.gguf
} > final-pins

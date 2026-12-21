#!/bin/sh
# Build the isolated adapter against the already-pinned stock libraries.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 LLAMA_DIR LIB_DIR OUTPUT" >&2
    exit 2
fi
llama=$(cd "$1" && pwd)
lib=$(cd "$2" && pwd)
output=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
test ! -d "$output"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "${LWIE_SRC:-$(git -C "$here" rev-parse --show-toplevel)}" && pwd)
rev=7b923e60af99239b876f33c192b736623ab573cf
test "$(git -C "$llama" rev-parse HEAD)" = "$rev"
git -C "$llama" diff --quiet HEAD -- common include src ggml vendor
stock=$repo/benchmarks/adapters
test "$(git hash-object "$stock/llama.cpp")" = c7168157a327e62411360c850f56bf6a77a6151f
test "$(git hash-object "$stock/mtp.hpp")" = 24c0ba9bdb362edb58222816e393ca83fc2a407b
for name in llama-common llama ggml ggml-base ggml-cpu ggml-blas ggml-metal; do
    test -f "$lib/lib$name.1.dylib"
    test "$lib/lib$name.dylib" -ef "$lib/lib$name.1.dylib"
done
temporary=$(mktemp "${output}.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
"${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -Werror \
    -I"$llama/common" -I"$llama/include" -I"$llama/ggml/include" -I"$llama/vendor" \
    "-DLWIE_STOCK_ADAPTER_SOURCE=\"$stock/llama.cpp\"" \
    "$here/adapter.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama-common -lllama -lggml -lggml-base \
    -o "$temporary"
chmod 755 "$temporary"
mv -f -- "$temporary" "$output"

#!/bin/sh
set -eu
src="$(cd "$1" && pwd)"
lib="$(cd "$2" && pwd)"
exec c++ -std=c++17 -O3 -Wall -Wextra -Werror \
    -I"$src/common" -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    "$(dirname "$0")/llama.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama-common -lllama -lggml -lggml-base -o "$3"

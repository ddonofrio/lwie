# Run and rebuild the fifth study

[Return to the index](README.md) · [Method](method.md)

Install the benchmark packages as described for the [first study](../omnicoder-m5-pro-v2/reproduce.md#install-the-tools). Run every command from the repository root.

```sh
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
export PROTO="$PWD/benchmarks/results/omnicoder-m5-pro-v6/protocol"
export RUNNER="$PWD/benchmarks/results/omnicoder-m5-pro-v5/protocol/battery.py"
```

## Rehearse without a device

```sh
(cd "$PROTO" && "$BENCHPY" -B -m unittest)
```

## Measure on the Mac

The runner of the [fourth study](../omnicoder-m5-pro-v5/reproduce.md#measure-on-the-mac) builds and measures. [series.py](protocol/series.py) gives it the cases and rounds of this one. `WORK` is a new folder.

```sh
alone() { lockf -kt 0 "/private/tmp/lwie-native-$UID.lock" /usr/bin/caffeinate -i "$@"; }
alone "$BENCHPY" -B "$RUNNER" "$WORK" build --revision fb37050a --model "$MODEL" --head "$HEADFILE"
alone "$BENCHPY" -B "$PROTO/series.py" "$WORK"
```

`series.py` may drop the file cache, so it needs a `sudo` that asks for no password. It runs the three rounds of llama.cpp and the two of LWIE. The published values took the first two rounds of llama.cpp from the fourth study. `gather` joins both work folders:

```sh
"$BENCHPY" -B "$PROTO/publish.py" gather "$FOURTH_WORK" "$SESSION" "$WORK"
```

## Judge the replies that part

[teacher.cpp](protocol/teacher.cpp) uses the library of the pinned llama.cpp. `LLAMA` is its source folder and `LLAMA_LIB` the folder of its library.

```sh
c++ -std=c++17 -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" "$PROTO/teacher.cpp" -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o /tmp/teacher
alone "$BENCHPY" -B "$PROTO/judge.py" "$WORK" /tmp/teacher "$MODEL" "$PWD/benchmarks/results/omnicoder-m5-pro-v6/judged.json"
```

## Publish and rebuild offline

```sh
export SERIES="$PWD/benchmarks/results/omnicoder-m5-pro-v6"
"$BENCHPY" -B "$PROTO/publish.py" package "$WORK" "$WORK/release"
"$BENCHPY" -B "$PROTO/publish.py" reproduce "$WORK/release" /tmp/omnicoder-m5-pro-v6
rm -rf "$SERIES/data/results" && cp -R "$WORK/release/results" "$SERIES/data/"
grep -v ' evidence/' "$WORK/release/SHA256SUMS" > "$SERIES/data/SHA256SUMS"
"$BENCHPY" -B "$PROTO/publish.py" report "$SERIES" "$SERIES/report.md"
"$BENCHPY" -B "$PROTO/publish.py" readme "$SERIES" README.md
```

`package` leaves out the names of the other programs of the Mac. `reproduce` checks every byte of the package and rebuilds the values and charts from its records. The repository takes the results and leaves the records out.

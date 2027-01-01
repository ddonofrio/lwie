# Run and rebuild the fourth study

[Return to the index](README.md) · [Method](method.md)

Install the benchmark packages as described for the [first study](../omnicoder-m5-pro-v2/reproduce.md#install-the-tools). Run every command from the repository root.

```sh
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
export PROTO="$PWD/benchmarks/results/omnicoder-m5-pro-v5/protocol"
```

## Rehearse without a device

```sh
"$BENCHPY" -B -m unittest discover -s "$PROTO"
```

## Measure on the Mac

`MODEL` and `HEADFILE` are the target model and the standalone prediction head of the first study. `WORK` is a new folder on their APFS volume and outside the home folders. The stock binaries must be at the paths of the published manifests.

```sh
alone() { lockf -kt 0 "/private/tmp/lwie-native-$UID.lock" /usr/bin/caffeinate -i "$@"; }
alone "$BENCHPY" -B "$PROTO/battery.py" "$WORK" build --revision origin/main --model "$MODEL" --head "$HEADFILE"
alone "$BENCHPY" -B "$PROTO/battery.py" "$WORK" pilot
alone "$BENCHPY" -B "$PROTO/battery.py" "$WORK" measure
```

The build records the digest of every file. The pilot runs five short processes and checks their replies. `measure` takes about six hours. To pause, create the file `$WORK/stop`; the run ends before the next process. Remove the file and start `measure` again to continue.

## Publish and rebuild offline

```sh
export SERIES="$PWD/benchmarks/results/omnicoder-m5-pro-v5"
"$BENCHPY" -B "$PROTO/publish.py" package "$WORK" "$WORK/release"
"$BENCHPY" -B "$PROTO/publish.py" reproduce "$WORK/release" /tmp/omnicoder-m5-pro-v5
rm -rf "$SERIES/data/results" && cp -R "$WORK/release/results" "$SERIES/data/"
grep -v ' evidence/' "$WORK/release/SHA256SUMS" > "$SERIES/data/SHA256SUMS"
"$BENCHPY" -B "$PROTO/publish.py" report "$SERIES" "$SERIES/report.md"
"$BENCHPY" -B "$PROTO/publish.py" readme "$SERIES" README.md
```

`package` leaves out the names of the other programs of the Mac. `reproduce` checks every byte of the package and rebuilds the values and charts from its records. The repository takes the results and leaves the records out.

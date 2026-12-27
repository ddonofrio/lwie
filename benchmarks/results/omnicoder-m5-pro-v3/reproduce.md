# Run and rebuild the second study

[Return to the index](README.md) · [Method](method.md)

Install the benchmark packages as described for the [v0.0.1 study](../omnicoder-m5-pro-v2/reproduce.md#rebuild-the-figures-offline). Run every command from the repository root.

```sh
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
export SERIES="$PWD/benchmarks/results/omnicoder-m5-pro-v3"
export PROTO="$SERIES/protocol"
```

## Rehearse without a device

The rehearsal builds a synthetic work folder from the published v0.0.1 observations, packages it and writes a report whose title and figures carry the synthetic label. It takes about a minute.

```sh
out=$(mktemp -d)
"$BENCHPY" -B "$PROTO/rehearse.py" "$out"
"$BENCHPY" -B "$PROTO/publish.py" reproduce "$out/series/data" "$out/offline"
```

## Measure on the Mac

Start once the Qwen3.5 changes are in `main` and the machine is free. `CURRENT` is the full revision under test. `MODEL` and `HEADFILE` are the target model and the standalone prediction head of the v0.0.1 study. `WORK` must be on their APFS volume and outside the home folders, because the manifests record absolute paths.

The parallel instrument patches the sources of the version it measures. The [installer](parallel/install.py) applies the published v0.0.1 driver with the few lines that later versions need, and stops when a source line that it edits has changed. Run the study tests on the revision under test first. They apply the installer to it.

```sh
export WORK=$(mktemp -d /private/var/tmp/lwie.XXXXXXXX)
export LOCK="/private/tmp/lwie-native-$UID.lock"
export CURRENT=$(git rev-parse origin/main)
export LC_ALL=C
alone() { lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i "$@"; }
alone sh "$PROTO/build.sh"
alone "$BENCHPY" -B "$PROTO/run.py" "$WORK" pilot
alone "$BENCHPY" -B "$PROTO/run.py" "$WORK" prepare
alone "$BENCHPY" -B "$PROTO/run.py" "$WORK" measure
```

The [build](protocol/build.sh) makes both versions with the same compiler and records every hash. The pilot runs each build once at 10K, and the ordinary load at 110K, checks the outputs and records the effective settings and the Metal allocation. The long run is the first device check of eight shared prompt blocks as served. `prepare` freezes the manifests. `measure` continues after the last finished process when it starts again.

`run.py "$WORK" measure --again` runs llama.cpp and v0.0.1 again in the same work folder. It uses the stock binaries of the v0.0.1 study, at the paths and with the hashes that the published manifests name. [When it is needed](method.md#repeated-values)

## Publish

The report and the README section of this study were [withdrawn](../README.md#speed-is-being-measured-again). These commands wrote them.

```sh
"$BENCHPY" -B "$PROTO/publish.py" package "$WORK" "$SERIES/data"
"$BENCHPY" -B "$PROTO/publish.py" report "$SERIES" "$SERIES/report.md"
"$BENCHPY" -B "$PROTO/publish.py" readme "$SERIES" README.md
```

The last command replaced the Performance section of the repository README. It now stops, because the report and charts that the section links to are gone. When the machine processed prompts faster at the control points, the section states the shift beside its values. The command stops at any other failed control point.

## Rebuild the figures offline

After publication, this command checks every published file, replays the output validation and regenerates the tables and charts on any machine.

```sh
"$BENCHPY" -B "$PROTO/publish.py" reproduce "$SERIES/data" "$(mktemp -d)/offline"
```

It requires byte-identical JSON and CSV. The charts appear in the output folder. The release holds none.

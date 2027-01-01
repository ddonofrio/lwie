# Run and rebuild the third study

[Return to the index](README.md) · [Method](method.md)

Install the benchmark packages as described for the [first study](../omnicoder-m5-pro-v2/reproduce.md#install-the-tools). Run every command from the repository root.

```sh
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
export SERIES="$PWD/benchmarks/results/omnicoder-m5-pro-v4"
export PROTO="$SERIES/protocol"
```

## Rehearse without a device

The rehearsal builds a synthetic work folder from the observations of the first study, packages it and writes a report whose title and figures carry the synthetic label. It reads the records that the [package of the first study](../omnicoder-m5-pro-v2/reproduce.md#replay-the-preserved-parent-and-extend-the-run) and its parallel one put in `evidence`. Copy both folders beside the results of that study first, and keep them out of Git. The tests that need them are skipped without them.

```sh
out=$(mktemp -d)
"$BENCHPY" -B "$PROTO/rehearse.py" "$out"
"$BENCHPY" -B "$PROTO/publish.py" reproduce "$out/series/data" "$out/offline"
```

## Measure on the Mac

`CURRENT` is the full revision under test. `MODEL` and `HEADFILE` are the target model and the standalone prediction head of the first study. `WORK` must be on their APFS volume and outside the home folders, because the manifests record absolute paths. The stock binaries must be at the paths of the published manifests.

Run the study tests on the revision under test first. They apply the parallel installer to it.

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

The [build](protocol/build.sh) records every hash. The pilot runs both engines at 10K and the ordinary load at 110K, checks the outputs and records the effective settings. `prepare` freezes the manifests. `measure` runs the long schedule under the [measuring rule](method.md#starting-condition).

To pause, create the file `$WORK/stop`. The run ends before the next process. Remove the file and start `measure` again to continue after the last finished process.

Then run the [joint passes](protocol/joint.py) of several requests with MTP on, and the [memory](protocol/memory.py) of both engines:

```sh
alone "$BENCHPY" -B "$PROTO/joint.py" "$WORK" build
alone "$BENCHPY" -B "$PROTO/joint.py" "$WORK" measure
alone "$BENCHPY" -B "$PROTO/memory.py" "$WORK" measure --round 1
alone "$BENCHPY" -B "$PROTO/memory.py" "$WORK" measure --round 2
```

The points of one to eight requests of 10K come from a later revision:

```sh
"$BENCHPY" -B "$PROTO/again.py" "$WORK" build --revision 006c8ea0
alone "$BENCHPY" -B "$PROTO/again.py" "$WORK" measure
```

## Publish

```sh
"$BENCHPY" -B "$PROTO/publish.py" package "$WORK" "$WORK/release"
"$BENCHPY" -B "$PROTO/joint.py" "$WORK" export --to "$WORK/joint-evidence"
"$BENCHPY" -B "$PROTO/memory.py" "$WORK" export --to "$WORK/memory-evidence"
"$BENCHPY" -B "$PROTO/again.py" "$WORK" export --to "$WORK/again-evidence"
"$BENCHPY" -B "$PROTO/publish.py" refresh "$WORK/release" --joint "$WORK/joint-evidence" --memory "$WORK/memory-evidence" --again "$WORK/again-evidence"
"$BENCHPY" -B "$PROTO/publish.py" reproduce "$WORK/release" "$WORK/offline"
rm -rf "$SERIES/data/results" && cp -R "$WORK/release/results" "$SERIES/data/"
(cd "$WORK/release" && find evidence -name experiment.json | cpio -pdmu "$SERIES/data")
grep -E " results/|/experiment.json$" "$WORK/release/SHA256SUMS" > "$SERIES/data/SHA256SUMS"
"$BENCHPY" -B "$PROTO/publish.py" report "$SERIES" "$SERIES/report.md"
"$BENCHPY" -B "$PROTO/publish.py" readme "$SERIES" README.md
```

The last command replaces the Performance section of the repository README, with its tables and charts.

`reproduce` checks every file of the package, replays the output validation and regenerates the tables and charts. It requires equal JSON and CSV. Only the digests of the tools that a summary names may differ. The repository takes the results, the manifests and the checksums of both, and leaves the records out.

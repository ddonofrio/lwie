# Reproduce the OmniCoder measurements

Read the [report](report.md) for scope, sample counts and interpretation. The release includes the instruments, original token IDs, references, observations, host traces, compressed ledgers and their SHA-256 digests. A reader can regenerate the published figures on a CPU. A new measurement needs the target hardware and locally supplied GGUF files.

## Rebuild the figures offline

Use the checkout containing this report. Install the [pinned packages](../../requirements.txt) once with Python 3.13. The test and reproduction commands use the installed packages and the committed evidence.

```sh
python3.13 -m venv .build/benchmark-venv
.build/benchmark-venv/bin/python -m pip install -r benchmarks/requirements.txt
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
export SERIES="$PWD/benchmarks/results/omnicoder-m5-pro-v2"
export PROTO="$SERIES/protocol"
export PAR="$SERIES/parallel"
export PYTHONPATH="$PWD:$PWD/benchmarks:$PROTO:$PAR"
( cd "$SERIES/data" && shasum -a 256 -c SHA256SUMS )
out=$(mktemp -d)
"$BENCHPY" -B "$PROTO/release.py" reproduce "$SERIES/data" "$out/regenerated"
( cd "$SERIES/parallel-data" && shasum -a 256 -c SHA256SUMS )
"$BENCHPY" -B "$PAR/evidence.py" reproduce "$SERIES/parallel-data" "$out/parallel"
"$BENCHPY" -B "$PROTO/closing.py" "$SERIES" "$out/report.md"
cmp "$SERIES/report.md" "$out/report.md"
```

The [reader](protocol/release.py) checks every release file before unpacking. The [archive reader](protocol/archive.py) checks each volume and restores regular files in an empty directory. Each `traces-*.tar.xz` is a complete tar archive. Read an individual ledger with `gzip -dc`. The absolute paths in each manifest identify the original binaries. Reproduction reads the relative inputs and the archived evidence.

The reader replays output validation, recomputes summaries and regenerates the data tables, images and coverage files. It requires the complete set of paths and byte-identical JSON and CSV. It reports exact image matches separately because a platform's rendering libraries can affect pixels. The two visit directories keep first use and reset separate. Match CSV run IDs to ledger entries and then to `evidence/<run_id>/`. A reset directory links to the first visit for the shared process output, host samples and commands.

The [report generator](protocol/closing.py) reads the two verified packages. It checks the parent cut and the short continuation's completion record, verifies the two parallel capacities and their parent digest, and matches each point to the experiment, manifest and exact run IDs in its CSV. The generated report takes its dates, sample counts, available intervals and draft counts from those packages.

## Build a new run on the Mac

The [build script](protocol/build.sh) lists the separate source checkouts, compiler switches, library copies, symlinks, executable builds and hash commands. The recorded stock libraries came from a prebuilt CMake Release checkout. The script includes the equivalent CMake configuration for a fresh build. The experiment identifies each executable and library by digest because absolute build paths and toolchains can affect binaries.

Provide absolute paths in the environment. `LLAMA` points to clean stock llama.cpp at `7b923e60af99239b876f33c192b736623ab573cf`. `MODEL` points to the OmniCoder target, `HEADFILE` to the standalone block and `MERGED` to the combined container. Check their digests against the [tensor comparison](../../omnicoder-mtp.md). Use one machine-wide lock shared with every inference job.

```sh
export WORK=$(mktemp -d /private/tmp/lwie.XXXXXXXX)
export LOCK="/private/tmp/lwie-native-$UID.lock"
export LC_ALL=C
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i sh "$PROTO/build.sh"
run_lwie_trial() {
  script="$PROTO/$1.py"
  shift
  lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i "$BENCHPY" -B "$script" "$WORK" "$@"
}
```

Run each step from the repository root. The [corpus builder](protocol/inputs.py) uses the vocabulary reader in [tokenize.cpp](protocol/tokenize.cpp). The [diagnostic builder](protocol/diagnostics.py) supplies the separate prose and interview tasks for block D. The paired qualification uses the [native harness](protocol/paired.rs) from an isolated copy of the compute crate. Its two 10K lanes use 51,200 positions each. Both lanes share one resident model. The [qualification controller](protocol/qualify_pairs.py) checks four configurations with the recommended sampler, pins all inputs, and replays IDs and execution counters for each visit. Review the qualification before starting the long campaign.

The candidate build uses commit `a8eb13d0255e0100f3be0251149dcc1d5dc3f376`. Its source tree `8120f6aab7fccdfd4b4456cb1fcf55644e820ab5` also identifies the merged LWIE 0.0.1 base at `5f618bdbecd33383d7862dac5c0339b52b2c8852`. The earlier distinct revision supplies the historical comparison.

```sh
run_lwie_trial inputs
run_lwie_trial diagnostics
target=$(sed -n 's/^TARGET=//p' "$PROTO/build.sh")
cp -R "$WORK/$target/modules/apple-m5-pro/qwen3.5/compute" "$WORK/pair-src"
mkdir -p "$WORK/pair-src/examples"
cp "$PROTO/paired.rs" "$WORK/pair-src/examples/paired.rs"
printf '\n[workspace]\n' >> "$WORK/pair-src/Cargo.toml"
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i env CARGO_TARGET_DIR="$WORK/pair-target" cargo build --release --locked \
  --manifest-path "$WORK/pair-src/Cargo.toml" --example paired
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i "$BENCHPY" -B \
  "$PROTO/qualify_pairs.py" run "$WORK" "$WORK/model.gguf" \
  "$WORK/pair-target/release/examples/paired" "$WORK/source/inputs"
"$BENCHPY" -B "$PROTO/qualify_pairs.py" verify "$WORK"
```

## Replay the preserved parent and extend the run

The original controller scheduled the standard 131,072-position matrix. The published parent ledger is a historical cut containing 228 visits. It preserves the 32 capacity records and the eight-round results for 10K and 20K. The CPU replay restores the cut byte for byte and validates it against `parent-cut.json`. Running the original controller without that cut would pursue the full original schedule.

In a local measurement workspace, the original preparation uses the commands below. Each measured task needs verified stock references and a pilot that passes the dispatch and output checks. The paired qualification runs separately before the pilot.

```sh
run_lwie_trial preflight
run_lwie_trial preflight diagnostic
run_lwie_trial campaign
"$BENCHPY" -B "$PROTO/test_preview.py" "$WORK"
"$BENCHPY" -B "$PROTO/measure.py" "$WORK" prepare
```

With the prepared v2 workspace, frozen original ledger and matching `parent-cut.json` available, the short controller freezes a separate child manifest and plan. It records 41 processes and 82 visits in one matched round, covering 30K through 110K, the 100K historical build and the 10K prose and interview MTP cases. The controller checks the machine lock and ledger before resuming from the next scheduled event.

```sh
run_lwie_trial short prepare
run_lwie_trial short
"$BENCHPY" -B "$PROTO/release.py" package "$WORK" "$WORK/release"
"$BENCHPY" -B "$PROTO/release.py" reproduce "$WORK/release" "$WORK/offline"
```

The combined individual package contains both the preserved parent and the short child. Its summaries and figure CSVs keep the source experiment and manifest for each point. Logs and final markers remain attached to their own schedules.

The short ledger preserves both LWIE MTP conversation mismatches, including their raw observations and first differing token. The separate diagnostic summary links the replay with MTP disabled and the instrumented score probe. The offline release replay verifies both against the original streams, checks the common prefix and recomputes the token 770 margins. Stock favored token 49813 by 0.00114059 logit units and LWIE favored token 29262 by 0.00374413, with identical score bits on both visits within each engine. Figure 10 publishes code and prose. Its coverage file records both conversation arms as diagnostic evidence. [Conversation parity replay](data/results/conversation-replay.json) · [Diagnostic commands](diagnostic/README.md)

## Rebuild the parallel experiments

The [parallel driver](parallel/series.py) uses the frozen inputs of the archived parent cut. The two child experiments reserve 51,200 positions for each 50K lane and 12,288 for each 10K lane. Each child regenerates every single-lane reference at its own capacity. Its matched single request uses the same adapter as the concurrent runs. All measurements use 1,024 real output tokens per lane. Each parallel workload and mode has one observed process with both visits.

Run from the LWIE checkout with the same environment as above. Use one exclusive machine lock for the build and every benchmark process. Supply the original stock checkout in `LLAMA`, the preserved parent workspace in `WORK` and the device lock in `LOCK`.

```sh
export PARALLEL_WORK=$(mktemp -d /private/tmp/lwie-parallel.XXXXXXXX)
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i sh "$PAR/build.sh"
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i \
  "$BENCHPY" -B "$PAR/series.py" "$PARALLEL_WORK"
"$BENCHPY" -B "$PAR/evidence.py" package "$PARALLEL_WORK" "$PARALLEL_WORK/release"
```

The [installer](parallel/install.py) prepares a private measurement module and SDK example inside an extracted source tree. The [stock adapter](parallel/stock/adapter.cpp) links the pinned parent libraries. Source and binary hashes, prompts, admission snapshots and both native visits accompany the measurements. The [parallel evidence reader](parallel/evidence.py) validates native lane clocks and reference outputs before it renders figures 2, 5 and 7. The [individual view](protocol/scope.py) supplies figures 1, 3, 4, 6, 8, 10 and 11. Figures 1 through 8 keep MTP on and MTP off in separate panels. Each panel keeps first and reset visits in separate files.

To generate a new report, place the validated original release in `data/` and the validated parallel release in `parallel-data/` under one report directory. Run `closing.py` with that directory. The report uses relative links and leaves the packages intact.

## Verify the instruments

```sh
"$BENCHPY" -B -m unittest discover -s benchmarks/tests
"$BENCHPY" -B -m unittest discover -s "$PROTO"
"$BENCHPY" -B -m unittest discover -s "$PAR"
"$BENCHPY" -B -m unittest discover -s "$PAR/stock"
"$BENCHPY" -B -m unittest discover -s "$SERIES/diagnostic"
```

The first command exercises the shared runner. The second covers this campaign's content classes, admission and control rules, archive safety, ledger round trip and report publication gates. The six pilot checks run separately with `test_preview.py` and the real data directory as shown above.

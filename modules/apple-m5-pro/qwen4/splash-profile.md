# Where a Splash decode cycle spends its time

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Journal entry [QWEN4-12](../../../.agents/investigations/qwen4-12.md) · [Issue #44](https://github.com/ddonofrio/lwie/issues/44)

Measured on 2026-12-24 on the Mac mini (M5 Pro, 24 GiB, macOS 27.2.1, AC power) with Splash 1.9.1 at `4250b8664936b2cfb21d556bea517c9dfe1961a8`. All 57 runs finished. Paths under `runtime/` and `dev/` belong to that tree. Each table names its runs, and [Commands](#commands) holds the command of each run.

## Answers

1. **Expert passes are the largest cost and the largest opening.** At 8 rows the experts take about 11.9 ms of a 23.0 ms cycle without host steps. Reading their bytes at the chip's stated bandwidth takes 6.4 ms.
2. **Splash already does the dense projections well.** At one row they run at about 90% of the stated bandwidth, and the head at 96%. A faster kernel of the same bytes can save about 0.5 ms there.
3. **Most host-step time overlaps GPU work.** Host steps span 42% of the cycle on `code`, close to the 43% that Splash recorded on 2026-12-22. The GPU is without work for 7% to 22% of a launch cycle.
4. **The waiting comes from experts read from the SSD.** It falls from 18.7 ms to 0.4 ms per cycle as misses fall from 81 to 5. With few misses the 41 cuts leave almost no waiting.
5. **A plain step takes 15.4 ms.** An 8-row cycle with its draft takes 25.7 to 25.9 ms, so it pays from about 1.7 tokens per cycle.
6. **Depth costs little.** At 100,000 tokens an 8-row cycle takes about 4 ms more. Sparse attention and its index explain about 1.3 ms and waiting about 1.7 ms.

## Results

Times are GPU milliseconds per cycle. A cycle's time is the median after the first 64 cycles. The [reader](../../../scripts/splash_profile.py) names in brackets say which of its reports gives a column.

### Noise

| Run | Trace | Cycle |
| --- | --- | ---: |
| `noise-off-1` | off | 25.69 |
| `noise-on-1` | on | 25.80 |
| `noise-on-2` | on | 25.87 |
| `noise-off-2` | off | 25.93 |

The two untraced runs differ by 0.24 ms, so a difference counts from 1.2 ms. The traced runs fall between them, so the trace's timings are used, and the range of all four runs is the same 0.24 ms.

### The launch's cycle

Runs `launch-*`, one sampled reply each [`profile`, `trace`]. *Without work* is time in which no buffer with real work ran.

| Prompt | Cycle | Verify rows | Tokens per cycle | Missing experts | Without work, median | Without work, mean | Share of the cycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` | 21.24 | 3.5 | 2.50 | 14.2 | 2.27 | 3.24 | 14.9% |
| `code-new` | 25.68 | 4.6 | 3.69 | 26.2 | 4.34 | 5.66 | 21.9% |
| `prose` | 20.53 | 3.8 | 2.02 | 7.0 | 1.08 | 1.46 | 7.4% |
| `prose-new` | 20.81 | 3.6 | 2.15 | 9.2 | 1.59 | 2.09 | 10.2% |

The share uses means. Tokens per cycle come from one reply and are not a speed result. [Issue #42](https://github.com/ddonofrio/lwie/issues/42) holds those.

### Kernels

Runs `kernels-rows8`, `kernels-plain` and `deep-kernels`, 32 cycles after the first 64 in the short ones. *Alone* gives each dispatch its own command, so it adds a command's start [`profile`, attributed]. *Back to back* runs the dispatches of one kernel in one command [`profile`, census].

| Whole cycle | 8 rows | Plain, 1 row |
| --- | ---: | ---: |
| Fused, after 64 cycles | 24.09 | 16.02 |
| Fused, all cycles, as the census prints it | 27.36 | 18.57 |
| Every dispatch alone | 32.52 | 24.91 |
| The captured cycle, one command without host steps | 23.03 | 13.73 |
| Every kernel back to back | 21.20 | 11.73 |

Outside the experts, a dispatch alone takes about 4 µs longer than back to back: 14.2 ms against 11.1 ms over 767 dispatches at 8 rows. The fused cycle does not pay that. The sum of separate dispatches is therefore larger than the cycle and only ranks kernels.

| Part of the trunk, each dispatch alone [`dispatches`] | Dispatches | 8 rows | Plain | 8 rows, 100,000 tokens |
| --- | ---: | ---: | ---: | ---: |
| Expert passes | 160 | 15.38 | 10.29 | 14.57 |
| Mixer projections | 252 | 7.30 | 6.61 | 7.14 |
| Expert repack, for experts just read | 40 | 2.94 | 3.46 | 2.56 |
| Expert routing | 198 | 1.39 | 1.33 | 1.32 |
| Recurrent | 30 | 0.68 | 0.60 | 0.68 |
| Hyper-connections | 82 | 0.61 | 0.53 | 0.58 |
| Attention | 30 | 0.31 | 0.28 | 0.89 |
| Expert combine | 40 | 0.24 | 0.19 | 0.23 |
| Sparse index | 10, 40 at depth | 0.06 | 0.04 | 0.74 |
| N-gram table, position tables and row copies | 10 to 11 | 0.09 | 0.06 | 0.09 |
| **Target trunk** | 852 to 883 | 29.00 | 23.39 | 28.78 |
| **Draft** | 91 | 1.77 | none | 1.80 |
| **Head, selection and commit** | 23, 11 plain | 1.75 | 1.52 | 1.71 |

Mixer projections include the shared expert and the hyper-connection matrices. The kernel names (`attention_q8_…`) confirm int8 K/V.

### Headroom

The bytes come from the shapes and formats of [issue #46](https://github.com/ddonofrio/lwie/issues/46) and the distinct experts of the captured cycles. The bound reads them once at 307 GB/s. The time of the experts is the captured cycle minus every other kernel back to back, so it also holds what kernels wait for each other.

| Work | Bytes | Bound | Splash | Largest possible gain |
| --- | ---: | ---: | ---: | ---: |
| Experts, 8 rows | 1.98 GB | 6.4 | 11.9 | 5.5 |
| Experts, plain | 0.55 GB | 1.8 | 4.3 | 2.6 |
| Mixer projections, plain (`gguf_column_a`, `_fused`, `_l`, `_u`) | 1.54 GB | 5.0 | 5.5 | 0.5 |
| Head, plain (`gguf_column_a_f32`) | 0.42 GB | 1.36 | 1.41 | 0.05 |

The gains are limits for a kernel that reads the same bytes. No kernel reaches the stated bandwidth, and an expert's rows also cost arithmetic. LWIE can also read fewer bytes, with fewer distinct experts per cycle or another layout, and this table does not bound that.

**The figure for the experts is the cautious one.** In the captured cycle every routed expert is already resident. Its repack runs with the job count that the last host step left, and takes at most 0.5 ms of the 11.9. With each dispatch alone the passes take 15.38 ms, or about 14.7 ms less 4 µs for each of the 160 dispatches. Against that figure the opening is 8.3 ms. Why the passes cost more alone is not established.

The 1.98 GB come from `kernels-rows8`, with 29.0 distinct experts per block. The 1.90 GB below come from `rows-8-1` and `rows-8-2`, with 27.9.

### Cost by rows

Runs `rows-T-1` and `rows-T-2` [`rows`]. Distinct experts are per block, from eight captured cycles.

| Rows | Cycle, both passes | Median | Distinct experts | Expert bytes, GB |
| ---: | --- | ---: | ---: | ---: |
| 1 | 17.03, 16.62 | 16.83 | 8.0 | 0.55 |
| 2 | 19.60, 19.52 | 19.56 | 12.9 | 0.88 |
| 3 | 21.44, 21.48 | 21.46 | 16.8 | 1.14 |
| 4 | 20.76, 20.35 | 20.55 | 18.5 | 1.26 |
| 5 | 22.98, 22.32 | 22.65 | 23.5 | 1.60 |
| 6 | 25.29, 24.89 | 25.09 | 22.2 | 1.51 |
| 7 | 25.25, 24.69 | 24.97 | 26.0 | 1.77 |
| 8 | 25.54, 24.87 | 25.20 | 27.9 | 1.90 |
| 9 | 27.05, 26.84 | 26.94 | 29.5 | 2.01 |
| 10 | 27.00, 26.42 | 26.71 | 33.5 | 2.29 |
| 11 | 27.58, 27.36 | 27.47 | 30.7 | 2.09 |
| 12 | 28.71, 28.36 | 28.54 | 30.2 | 2.06 |
| 13 | 28.94, 29.19 | 29.06 | 34.5 | 2.35 |
| 14 | 29.80, 30.28 | 30.04 | 39.8 | 2.71 |
| 15 | 30.28, 30.52 | 30.40 | 38.3 | 2.61 |
| 16 | 30.62, 31.36 | 30.99 | 43.2 | 2.94 |

The fitted line is 18.10 ms plus 0.86 ms per row, draft included. Its largest residual is 2.13 ms, at one row, which the line overstates. Eight rows route 64 experts per block and touch 28 distinct ones.

Rows that copy tokens, without a draft (`plain-1` to `plain-16`):

| Rows | 1 | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cycle | 15.37 | 17.24 | 18.45 | 20.00 | 23.84 |

### Dispatches

A cycle with a draft runs 967 dispatches: 91 in the draft, 853 in the trunk and 23 after it. A plain step runs 863. At 100,000 tokens a drafted cycle runs 997, because the sparse index adds three to each of the 10 attention blocks.

### Host steps and misses

Runs `store-*` and `counting`, 8 rows [`trace`, `profile`]. The three phases of a host step add up to *step time*. Its overlap is the part that ran beside GPU work.

| Store | Resident | Missing experts | Cycle | Without work, median | Without work, mean | Step time, mean | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8.00 GB | 4,431 | 80.8 | 38.63 | 14.78 | 18.70 | 27.13 | 31% |
| 9.90 GB | 5,546 | 42.5 | 30.19 | 6.87 | 9.20 | 17.93 | 49% |
| 11.72 GB, the launch's | 6,614 | 21.1 | 25.78 | 3.03 | 4.08 | 12.99 | 69% |
| 12.72 GB | 7,200 | 15.5 | 24.92 | 2.48 | 3.01 | 11.94 | 75% |
| 11.72 GB, `counting` | 6,237 | 5.2 | 22.72 | 0.07 | 0.45 | 9.93 | 96% |

- A missing expert costs about 0.2 ms of waiting. Most of it is the host's work, which includes the read. The pickup of a step waits 0.03 ms per cycle in total.
- **A store 1 GB larger is unresolved, not discarded.** The cycle falls by 0.86 ms, 3.3%. One pair of runs cannot resolve less than 1.2 ms. The other evidence points to a real effect: the cycle falls at every step of the four stores, and 5.6 fewer misses at 0.2 ms each predict about 1.1 ms. Repeat the two stores in the order ABBA, as item 0 did, to resolve it.

### Depth

Runs `deep-*` at about 100,000 tokens. The prompts differ, so part of the change is the text.

| Step | About 1,000 tokens | About 100,000 tokens | Without work, median, short and deep |
| --- | ---: | ---: | --- |
| Launch's rows, `code` and `code-100k` | 21.24 | 25.52 | 2.27 and 3.11 |
| Plain | 15.37 | 17.08 | 1.83 and 2.72 |
| 8 rows | 25.80 | 29.77 | 3.23 and 4.95 |

### Trace against census

The rule asks both instruments for the same waiting within 1 ms. The census subtracts its captured cycle from a fused time that covers every cycle, warm-up included. Its difference also holds the repack of the experts each block really read. The reader now also subtracts it from the median after 64 cycles. That second figure was added after the run, so both are shown.

| Run | Trace, median | Trace, mean | Census as printed | Census after 64 cycles |
| --- | ---: | ---: | ---: | ---: |
| `deep-plain` | 2.72 | 3.15 | 3.35 | 2.51 |
| `deep-rows8` | 4.95 | 6.81 | 5.54 | 4.82 |
| 8 rows, short: `noise-on-1` against `rows-8-1` and `rows-8-2` | 3.23 | 4.30 | 1.98, 2.17 | 1.34, 1.38 |

The medians agree in the two runs that hold both instruments. The mean of `deep-rows8` does not, because slow cycles raise it. For 8 rows on a short prompt the figures come from different runs and differ by more than 1 ms, so that waiting **stays open between 1.3 and 3.2 ms**.

### Limits of these results

- **One prompt family.** The kernel, row and store runs all continue `code`. One reply was measured per launch prompt.
- **Stores still filling.** `rows-1`, `rows-4`, `counting`, `kernels-auto` and `kernels-plain` ended with fewer than 6,614 residents, so their misses include first reads.
- **`deep-kernels`** ran 32 cycles and drops none. Only its kernel times are used.
- **`deep-plain` and `deep-rows8`** hold about 8 extra census cycles in their traces.
- **`code-100k`** holds literal control tokens. The runs read them as control tokens, 99,863 for the text. Read as plain text they are 99,978.
- **Raw data.** The logs, traces and lists stay on the Mac in `~/lwie-splash-profile/out`. The archive of the readings has SHA-256 `b8883f9337fb860afdc4fb1bcb4abbc382073d6a10129f32bdd28c919ae9d75e`.

### What this means for LWIE

- [#52](https://github.com/ddonofrio/lwie/issues/52) has the largest target: 5.5 to 8.3 ms of a cycle in the expert passes at 8 rows, for the same bytes read.
- [#53](https://github.com/ddonofrio/lwie/issues/53): each avoided miss is worth about 0.2 ms. The launch's code prompts miss 14 to 26 experts per cycle. Do not read the larger store as a discard.
- [#54](https://github.com/ddonofrio/lwie/issues/54): cutting the command at every block leaves almost no waiting when few experts miss and the passes over resident experts run beside each step.
- [#50](https://github.com/ddonofrio/lwie/issues/50): the draft takes 1.8 ms with each dispatch alone. A verify row costs about 0.86 ms.

## What a cycle is

One decode cycle is one Metal command with these parts, in order.

1. **Draft.** Eight rows through the draft model, its head and the tree of proposals. The draft's layers normally run ahead, in a tail behind the previous cycle (`Runtime::encodeDraftAhead`).
2. **Target trunk.** The verify rows through 40 blocks. The n-gram table and each block's experts stream, so the command is cut into 41 host steps: one for the table (`Qwen4Steps::addVerifyInput`) and one per block (`ExpertStore::addLoad`). Issue #41 counted 40.
3. **Head, selection and commit.**

At each host step the GPU signals the CPU, which picks the step up, does its work and commits the next buffer. The passes over experts that were already resident run on the GPU **beside** the step. One GPU thread spins until the step returns, to keep the GPU awake.

Two consequences shape the measurement.

- Splash's own counters for a step (pickup, work, resume) overlap the passes beside it. `resume` ends when the next buffer starts, which also waits for those passes. The recorded 9.3 s of host steps in 21.8 s of decode is therefore an upper bound of the waiting, and its overlap needs timestamps of every buffer.
- Splash's GPU time of a cycle runs from its first buffer to its last, so it includes the waits.

## Instruments

| Figure | Instrument |
| --- | --- |
| Time of a cycle, its rows and tokens | `decode-profile --step-log on`. It logs only the steps Splash sizes itself, so runs with fixed rows give GPU time and tokens per cycle |
| GPU time per kernel, dispatch alone | `--attribute on`: each dispatch is its own command, which adds a command's start to each |
| GPU time per kernel, back to back | `--census on`: the dispatches of one kernel in one command |
| Cost of the cuts | Census: a captured cycle runs the same dispatches as one command without host steps. The fused cycle minus it is what the 41 cuts cost |
| Waiting against overlap | A buffer trace, added to a separate copy of Splash |
| Distinct experts per block | `--census on` reads the selection of every block in eight cycles. `--experts on` reads one cycle |

**The buffer trace.** [`splash_profile.py instrument`](../../../scripts/splash_profile.py) adds LWIE's own lines to the copy's instrumented Metal backend, which only Splash's tools link. For each command it records the GPU start and end of every buffer and the CPU times of every host step, on one clock. It keeps them in memory and writes them at exit. The analysis calls a moment *waiting* only if no buffer with real work was running, and splits it by what the host did then.

**Limits known before the run.**

- The census runs an expert pass alone with the routing of the cycle's last block, so read expert passes from the attributed run and the captured cycle.
- The tool runs up to four lanes' worth of buffers and no server. It loads the vision tower, as the launch does. Its cycles can differ slightly from the served ones, which [issue #42](https://github.com/ddonofrio/lwie/issues/42) measures.
- `--expert-memory off` needs 16.25 GiB for the experts alone and does not fit. A greedy prompt that repeats the same experts gives the case without misses, and a store 1 GB larger gives the slope.
- A buffer's GPU start can precede its first useful work if Metal holds it for a dependency, so the trace can undercount waiting. The census difference checks it from the other side.

## Settings

Every run uses the launch's settings: int8 K/V, fp32 recurrent state, weights as stored, one lane, a static expert store of 11,718,763,792 bytes and an n-gram cache of 208,683,008 bytes. The sizes are explicit because the tool's automatic plan assumes four lanes and no SSD cache, and gives a different store. Accept a run only if its log says `6614 of 10240` or fewer residents in `11175 MiB`.

Sampled runs use the launch's temperature 1.0, top-k 20 and top-p 0.95. Greedy runs repeat the same text.

## Measurements

| # | Question of issue #44 | Runs |
| ---: | --- | --- |
| 0 | Noise, and whether the trace costs time | Two runs with the trace on and two with it off, in the order ABBA |
| 1 | The launch's cycle | Four short prompts, sampled, 512 cycles, with the trace |
| 2 | GPU time per kernel, cut cost, dispatches | 8-row steps and the launch's rows, attributed and census |
| 3 | A plain step | `--plain 1` with the trace, then attributed and census. `--plain` 2, 4, 8 and 16 for copied rows |
| 4 | Cost by rows | `--step-rows` 1 to 16, upward in one pass and downward in a second, with the census for distinct experts |
| 5 | Host steps with and without misses | 8-row greedy steps with stores of 8.0, 9.9, 11.72 and 12.72 GB, and the counting prompt at the launch's store |
| 6 | Depth of 100,000 tokens | Items 1, 2 and 3 on the 100,000-token prompt |

The first 64 cycles of a run are dropped: Splash learns the price of a row and fills the store in them.

## Rules fixed before the run

- **Noise.** Report the median of each run and the range between processes. A difference between two cases counts only if it exceeds five times the difference between the two equal runs of item 0.
- **The trace.** Use its timings if item 0 shows the traced cycles within that noise of the untraced ones. Otherwise use only its shares.
- **Overlap.** The waiting of the trace and the census difference must agree within 1 ms per cycle. If they do not, report both and leave the question open.
- **Headroom.** A kernel's bound is its time minus the bytes it must read at 307 GB/s, the bandwidth [Apple states](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/) for this chip. It is an estimate and an upper limit of what LWIE could save there.
- **Time, not speed.** Compare the time per cycle. Replies differ between runs even at temperature 0, and the tokens accepted per cycle move the speed. Issue #42's pilot saw the time per cycle vary by 2% to 3%.
- **A result that Splash already does something well** is recorded as such.

## Commands

Use an idle Mac with Splash's server and `lwied` stopped. The copy leaves `/Users/diego/code/splash` untouched. The build needs `host-step.metallib` by name: without it Splash only warns and runs its host steps without the spin, which changes the result.

```sh
SPLASH=/Users/diego/code/splash
COPY="$HOME/lwie-splash-profile/src"
OUT="$HOME/lwie-splash-profile/out"
LWIE="$PWD"
mkdir -p "$OUT"
git clone --no-hardlinks "$SPLASH/src" "$COPY"
git -C "$COPY" checkout --detach 4250b8664936b2cfb21d556bea517c9dfe1961a8
python3 -B scripts/splash_profile.py instrument "$COPY"
make -C "$COPY" -j10 build/splash.metallib build/host-step.metallib build/engine-tests/decode-profile
{ git rev-parse HEAD; git -C "$COPY" rev-parse HEAD; git -C "$COPY" diff | shasum -a 256; sw_vers; pmset -g batt; pmset -g therm; sysctl vm.swapusage; } > "$OUT/host.txt"
```

`MODEL_ROOT` is the installation that the launch loads, read from the running engine's arguments. The messages are the prompts of issue #42, whose thread saved them with their digests and token counts. `ids` renders each one as the launch does.

```sh
PYTHON="$SPLASH/src/.venv/bin/python"
MODEL_ROOT="$SPLASH/home/Library/Application Support/Splash/models/.resolved/2f199c0c85f48bcd8c0654d2682fa4a14c53c92b90126d301818b5f7d7678a39"
TOKENIZER="$MODEL_ROOT/tokenizer/tokenizer.json"
PROMPTS=/Users/diego/code/lwie/.build/qwen4-baseline-evidence/prompts
for name in code code-new prose prose-new code-100k; do
  "$PYTHON" -B scripts/splash_profile.py ids "$TOKENIZER" "$PROMPTS/$name.txt" "$OUT/$name.ids"
done
LAUNCH="--kv-format int8 --state-format fp32 --weights original --ple-memory 208683008 --widths 1"
STORE=11718763792
SAMPLED="--temperature 1.0 --seed 1000"
FUSED="--attribute off --step-log on"
# run NAME PROMPT_TOKENS OPTIONS...  A run stops the series if swap grew by more than 1 GB.
swap() { sysctl -n vm.swapusage | sed 's/.*used = \([0-9]*\).*/\1/'; }
SWAP=$(swap)
run() {
  name=$1; tokens=$2; shift 2
  "$COPY/build/engine-tests/decode-profile" "$COPY/build/splash.metallib" "$MODEL_ROOT" $LAUNCH \
    --prompt-tokens "$tokens" "$@" > "$OUT/$name.log" 2> "$OUT/$name.err" || { echo "$name failed"; return 1; }
  [ $(($(swap) - SWAP)) -lt 1000 ] || { echo "swap grew after $name"; return 1; }
}
# The subshell keeps the trace out of later runs.
traced() { ( export LWIE_BUFFER_TRACE="$OUT/$1.trace"; run "$@" ); }
```

The shell must split `$LAUNCH` into words. Use `sh` or `bash`, or `setopt shwordsplit` in zsh.

```sh
S="--expert-memory $STORE"
# 0. Noise and the cost of the trace.
A="1024 $S --prompt $OUT/code.ids --step-rows 8 --cycles 512 --answer-tokens 2048 $FUSED"
run noise-off-1 $A; traced noise-on-1 $A; traced noise-on-2 $A; run noise-off-2 $A
# 1. The launch's cycle.
for name in code code-new prose prose-new; do
  traced launch-$name 1024 $S --prompt "$OUT/$name.ids" --cycles 512 --answer-tokens 2048 $SAMPLED $FUSED
done
# 2. Kernels, cut cost and dispatches.
run kernels-rows8 1024 $S --prompt "$OUT/code.ids" --step-rows 8 --cycles 96 --attribute on --census on --dispatch-list "$OUT/kernels-rows8.list"
run kernels-auto 1024 $S --prompt "$OUT/code.ids" --cycles 96 --attribute on --census on --dispatch-list "$OUT/kernels-auto.list"
# 3. A plain step, and copied rows.
traced plain-1 1024 $S --prompt "$OUT/code.ids" --plain 1 --cycles 512 --answer-tokens 2048 $FUSED
run kernels-plain 1024 $S --prompt "$OUT/code.ids" --plain 1 --cycles 96 --attribute on --census on --dispatch-list "$OUT/kernels-plain.list"
for r in 2 4 8 16; do run plain-$r 1024 $S --prompt "$OUT/code.ids" --plain $r --cycles 256 --answer-tokens 2048 $FUSED; done
# 4. Cost by rows.
for t in $(seq 1 16); do run rows-$t-1 1024 $S --prompt "$OUT/code.ids" --step-rows $t --cycles 192 --answer-tokens 2048 --census on $FUSED; done
for t in $(seq 16 -1 1); do run rows-$t-2 1024 $S --prompt "$OUT/code.ids" --step-rows $t --cycles 192 --answer-tokens 2048 --census on $FUSED; done
# 5. Misses. The last store is the launch's plus 1 GB.
for bytes in 8000000000 9900000000 $STORE 12718763792; do
  traced store-$bytes 1024 --expert-memory $bytes --prompt "$OUT/code.ids" --step-rows 8 --cycles 512 --answer-tokens 2048 $FUSED
done
traced counting 1024 $S --prompt counting --step-rows 8 --cycles 512 --answer-tokens 2048 $FUSED
# 6. Depth.
traced deep-launch 101000 $S --prompt "$OUT/code-100k.ids" --cycles 320 --answer-tokens 2048 $SAMPLED $FUSED
traced deep-plain 101000 $S --prompt "$OUT/code-100k.ids" --plain 1 --cycles 320 --answer-tokens 2048 --census on $FUSED
traced deep-rows8 101000 $S --prompt "$OUT/code-100k.ids" --step-rows 8 --cycles 320 --answer-tokens 2048 --census on $FUSED
run deep-kernels 101000 $S --prompt "$OUT/code-100k.ids" --step-rows 8 --cycles 32 --attribute on --dispatch-list "$OUT/deep-kernels.list"
```

Read them with the same script.

```sh
python3 -B scripts/splash_profile.py profile "$OUT/launch-code.log"
python3 -B scripts/splash_profile.py trace "$OUT/launch-code.trace"
python3 -B scripts/splash_profile.py dispatches "$OUT/kernels-rows8.list" 96
python3 -B scripts/splash_profile.py rows "$OUT"/rows-*.log
```

Keep the copy until [issue #50](https://github.com/ddonofrio/lwie/issues/50) has built its tool there.

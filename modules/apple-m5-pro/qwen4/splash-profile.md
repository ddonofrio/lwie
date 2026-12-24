# Where a Splash decode cycle spends its time

[Back to the module](README.md) · Journal entry [QWEN4-12](../../../.agents/investigations/qwen4-12.md) · [Issue #44](https://github.com/ddonofrio/lwie/issues/44)

**This page holds the protocol. The results are pending: nothing here ran on the Mac yet.** Facts about Splash come from reading its source at `4250b8664936b2cfb21d556bea517c9dfe1961a8` (1.9.1). Paths under `runtime/` and `dev/` belong to that tree.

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

Keep the copy until [issue #50](https://github.com/ddonofrio/lwie/issues/50) has built its tool there. The logs stay in `$OUT` on the Mac.

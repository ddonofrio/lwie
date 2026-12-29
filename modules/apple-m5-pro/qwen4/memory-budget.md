# Where one more GB goes

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again) The runs predate the [rule for steady timing](../../../benchmarks/steady.md): the fan was automatic and no run has a verdict. Counts of experts, slots and bytes need no clock and stand.

[Back to the module](README.md) · Journal entry [QWEN4-28](../../../.agents/investigations/qwen4-28.md) · [Issue #53](https://github.com/ddonofrio/lwie/issues/53)

LWIE may use up to 1 GB more than Splash. This note asks where that memory gains the most tokens per second. **Experts are the best measured use of 1 GB in Splash.** It generates 5.6% faster on a long code reply and 3.0% on a long prose reply. LWIE's store starts larger than Splash's, and there the ranking of experts against the model's own prediction block is open. Experts stay the default until [a run in LWIE](#what-confirms-it-in-lwie) decides. GB is 10⁹ bytes and GiB is 2³⁰. Splash is read at `4250b8664936b2cfb21d556bea517c9dfe1961a8`.

**Since 27 December** the module stays within 1 GB of Splash's peak on short contexts too. [It took that memory from tables, not from experts](../../../benchmarks/results/qwen4-memory/README.md).

## Results

Measured on 2026-12-24 on the reference Mac (M5 Pro, 24 GiB, macOS 27.2.1) with a copy of Splash 1.9.1: 82 runs in two rounds, none failed. Within a case every run made the same text, so all differences are between equal cycles. Times are milliseconds of the mean cycle.

### Ranking

| Rank | Use | Gain in generation for each GB | Standing |
| ---: | --- | --- | --- |
| 1 | **More resident experts** | Long replies: +5.6% on code and +3.0% on prose, 6.2 and 3.0 tokens/s at Splash's rates. At 100,000 tokens +3.3% on code | Measured in Splash, to confirm in LWIE |
| 2 | The model's own block beside DFlash2 | -2.5% to +3.2%, or -1.5% to +1.9% for the 0.59 GB it takes | Estimate of [issue #50](https://github.com/ddonofrio/lwie/issues/50), which favors the block |
| 3 | A larger n-gram row cache | At most 0.4% to 1.4%, for removing every wait of that step (0.08 to 0.38 ms per cycle) | Measured limit. [Pull request 98](https://github.com/ddonofrio/lwie/pull/98) found that 32 MiB serve almost as many rows on recorded texts, which leaves room for 103 more experts |
| | Copies of the recurrent state | None in generation. A follow-up turn at 32,000 tokens gives its first token after 0.26 s in place of 11.30 ([report](../../../benchmarks/results/qwen4-prefix-reuse/README.md)), for 0.07 GB a copy | [Issue #94](https://github.com/ddonofrio/lwie/issues/94) |
| | Another layout of the experts | Nothing to buy: every layout of [issue #52](https://github.com/ddonofrio/lwie/issues/52) holds the same bytes | |
| | A cache of selected K/V blocks | None: the whole context of 131,072 tokens stays in memory | [Issue #41](https://github.com/ddonofrio/lwie/issues/41) |

This ranking holds at the size of Splash's store. For a gain per GiB, multiply by 1.07.

**The split.** By default the whole GB goes to experts, 587 slots. **At LWIE's size the choice between ranks 1 and 2 is open.** Its [plan](../../../.agents/investigations/qwen4-30.md) holds 8,526 slots at 131,072 tokens and 9,375 at an empty context, more than the 7,740 of the largest long run here. The block would take the room of 349 of them. At the rate between 1 and 1.92 GB those are worth 1.7% on code and nothing on prose, and the rate falls as the store grows. The block's estimate for the same memory is -1.5% to +1.9%. If the block wins on one kind of text only, it is a candidate to switch on there. Copies of the recurrent state come out of it only if follow-up turns need them in memory. The tokens/s apply the relative gain at temperature 0 and 4 fixed rows to the launch's rates of [issue #42](https://github.com/ddonofrio/lwie/issues/42), 112 and 102 tokens/s, so they are estimates.

### A larger store

| Case | Splash's cycle | 1.00 GB more | 1.92 GB more | Missing experts per cycle | Second `splash` run against the first |
| --- | ---: | --- | --- | --- | ---: |
| `longcode` | 23.03 | -1.13, -1.30 | -1.85, -1.71 | 12.4, 8.0, 5.3 | +0.02 |
| `longprose` | 19.20 | -0.58, -0.52 | -0.59, -0.44 | 3.7, 2.5, 2.0 | -0.09 |
| `code` | 22.55 | -0.32, -0.98 | -0.60, -0.65 | 13.8, 11.2, 10.1 | +0.12 |
| `new` | 25.38 | -2.02, -1.90 | -2.60, -2.53 | 22.8, 17.6, 14.1 | -0.09 |
| `code8` | 26.50 | -1.57, -1.81 | -2.25, -2.38 | 21.1, 15.5, 12.0 | +0.09 |
| `prose` | 19.46 | -0.55, -0.17 | +0.01, +0.17 | 7.4, 7.1, 7.1 | -0.35 |
| `deep` | 25.38 | -1.04, -0.60 | Not run | 21.5, 16.6 | -0.48 |

Each pair is the two repeats. The long cases count the last 1,501 of 3,000 cycles, and their missing experts cover the whole run. With only the first 128 cycles left out, as in the other cases, 1 GB gives -1.01 and -1.58 on `longcode` and -0.51 twice on `longprose`.

- **1 GB counts as a gain by the rule.** The cycle is shorter in both repeats of all seven cases. The mean gain over the five cases of the first round is 1.10 ms, and their largest noise 0.48.
- **1.92 GB count for code.** They add 0.57 ms to the gain of 1 GB on `longcode` and nothing on `longprose`.
- **The short prose case resolves nothing.** It touches 7,115 experts in all, so its three larger stores did the same work, and still their cycles differ by up to 0.8 ms. That is its real noise. Its misses are first uses, which no store avoids. The long cases were added for that reason, after seeing the first round.
- **The gain comes from less waiting.** On `longcode` the time without GPU work falls from 3.47 to 2.46 and 1.96 ms, and on `longprose` from 1.07 to 0.70 and 0.70.
- **More than 1.92 GB.** A store of 14.50 GB gave -0.92 and -1.03 on `code`. It fills only in long texts, so its value there is unknown.
- **Swap.** It rose from 549 to 1,281 MB during the first round, in runs of the two largest stores, and fell by 69 MB in the second. Memory pressure stayed normal. LWIE has to check its own swap at its own size.

### Read-ahead

The change of the cycle against Splash's one guess per block, two repeats. Negative is faster.

| Setting | `code` | `new` | `code8` | `prose` | `deep` | Right guesses per cycle, `code` |
| --- | --- | --- | --- | --- | --- | ---: |
| None | +1.09, +0.91 | +1.56, +1.63 | +1.47, +1.34 | -0.08, +0.35 | +1.21, +1.74 | 0 of 0 |
| One, if it leads by 0.25 | +0.64, +0.51 | +0.90, +1.02 | +1.00, +0.79 | -0.25, +0.17 | Not run | 1.3 of 4.6 |
| **One, as Splash** | 0 | 0 | 0 | 0 | 0 | 3.0 of 21.8 |
| Two | +0.48, +0.46 | +0.88, +0.97 | Not run | +0.11, +0.06 | Not run | 2.7 of 20.7 |
| Four | +0.54, +0.52 | +0.96, +0.96 | Not run | +0.19, +0.09 | Not run | 2.7 of 20.5 |

- **Wrong guesses cost less than the right ones give.** 86% of the guesses read on `code` are wrong, and turning them all off makes the cycle 1.0 ms longer. The runs do not separate what the wrong ones cost by themselves.
- **One guess per block is the best of the five settings** on code. The last column counts experts read whole, right ones first. With two or four guesses the bytes read per cycle on `code` rise from 56.5 to 62.5 and 62.9 MiB, so the depth took effect, while fewer experts finish in time.
- **A second guess is not discarded.** Its pieces share the four readers with the first guess. A second guess that starts only when the first is complete was not tried.
- **A better guess is the opening.** Each right guess per cycle is worth about 0.3 ms on `code`: with the threshold 1.7 fewer cost 0.58 ms, and with none 3.0 fewer cost 1.0. Only 14% of the guesses are right, and a better one takes no memory. [Issue #107](https://github.com/ddonofrio/lwie/issues/107) decides LWIE's read-ahead.
- **It costs no memory,** so LWIE can have it beside the larger store. All these runs had 6,614 slots. A larger store misses less, so read-ahead should give less there. That is not measured.
- Needed reads through the macOS file cache made `code` 0.79 and 0.64 ms slower.

### Handing memory to the K/V cache

A store for one request can keep experts in the room of a short context and give it up as the context grows. The cost at that moment, median of 20 [timed](compute/tests/store_handback.swift) steps, wall clock:

| Experts given up | Tokens of K/V | Free the buffer, allocate another and write it | Write over the same bytes | Move as many experts first |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 154 | 0.24 ms | 0.19 ms | 0.19 ms |
| 10 | 1,543 | 0.64 ms | 0.37 ms | 0.57 ms |
| 100 | 15,434 | 3.55 ms | 0.90 ms | 1.54 ms |
| 587 | 90,598 | 19.97 ms | 4.90 ms | Not run |

Ten experts at a time cost at most 1.2 ms every 1,543 tokens, under 0.02% of the time those tokens take. The real cost is the lost experts: on `longcode`, going back from 1.92 to 1 GB costs 0.57 ms per cycle.

### LWIE's own loop since then

[LWIE's cycle profile](cycle-profile.md#the-cycle) ran four prompts of 1,024 tokens, one short reply each, with 8,866 slots and the launch's sampling. It counts 0.2 to 1.7 missing experts per cycle. Its passes wait 0.22 to 0.60 ms for experts, a provisional time, and up to 0.21 ms of it is not a miss.

- **Short replies at short contexts.** That wait is the most that more slots or read-ahead can save there, about 1% to 3% of the cycle. A gain of that size still goes in if it is shown, and [issue #107](https://github.com/ddonofrio/lwie/issues/107) keeps read-ahead open. Many of these misses are probably first uses, which no slot avoids.
- **Long replies at short contexts** are not measured in LWIE. There the store fills, as in `longcode` and `longprose`.
- **Long contexts.** The K/V cache takes slots, and [issue #190](https://github.com/ddonofrio/lwie/issues/190) counts what that costs.

For context only: Splash missed 3.7 to 22.8 experts per cycle in the runs above with 4 rows. Store size, rows, sampling and texts all differ.

### What confirms it in LWIE

These two comparisons are still to run, on the [steady testbed](../../../benchmarks/steady.md).

1. **Experts.** Run LWIE's loop on the texts of `longcode` and `longprose` with the planned store and with 587 slots fewer, in mirrored order. The gain should have the same sign in both.
2. **The model's own block.** Time one block of LWIE's trunk. If the block's guess costs what issue #50 assumes or less, score both drafts together against 349 experts, which take the same 594 MB, at LWIE's own store size and on code and prose apart. This run decides between ranks 1 and 2. **Decided on 2026-12-28:** the block [costs what it gives](../../../benchmarks/results/qwen4-own-block/README.md#its-time-beside-the-draft), so the experts keep the memory.

### Limits

- The gains are Splash's. LWIE's store starts larger, so its next GB should give less: on `longcode` the first GB saves 1.21 ms and the next 0.92 GB save 0.57.
- Temperature 0 and a fixed number of rows, to compare equal texts. The launch samples and chooses its rows.
- One text for each case, all of it a first reply in a fresh process.
- The tool runs without Splash's server. Its process footprint was not recorded.

## The budget

The ceiling is 20.03 GB of process footprint while system swap stays level, as recorded in [issue #42](https://github.com/ddonofrio/lwie/issues/42).

| Context | Splash's peak | Room for LWIE |
| --- | ---: | ---: |
| Short | 18.11 GB | 1.92 GB |
| 32,000 tokens | 18.28 GB | 1.75 GB |
| 100,000 tokens | 19.03 GB | 1.00 GB |

The room is larger in a short context because the K/V cache is still small. One expert takes 1,703,936 bytes, as much as the K/V of 154 tokens. 1 GB holds 587 experts, 1.92 GB holds 1,127 and 1 GiB holds 630.

## Candidates before the device runs

These estimates were written before the runs and stay as they were. [The results](#results) replace them.

| Use | Memory | Expected gain in generation | Evidence |
| --- | ---: | --- | --- |
| More resident experts | 1 GB | 0.8 and 1.4 ms per cycle on the two code prompts, 0.4 and 0.5 on prose: about 2 to 7 tokens/s | Misses of the launch's cycles in #44, times the 27% that 1 GB took away at 8 rows, times 0.2 ms per miss |
| The same at 100,000 tokens | 1 GB | Unknown, no larger store ran there | |
| The model's own block beside DFlash2 | 0.59 GB | Between -1.5% and +1.9%, by an estimate that favors the block | [Issue #50](https://github.com/ddonofrio/lwie/issues/50). The same memory holds 349 experts |
| Experts in a faster, larger layout | None | Nothing to buy: every layout of [issue #52](https://github.com/ddonofrio/lwie/issues/52) holds the same bytes | |
| Copies of the recurrent state for follow-up turns | At most 0.17 GB each | None. It saves prompt time: Splash takes 40.8 s to read 100,000 tokens, and Qwen3.5 resumes a 10,500-token prompt in [25% of the full time](../../../.agents/investigations/prefix-01.md) | The K/V stays in place, so only the state is copied. 0.17 GB is Splash's whole lane state |
| A larger n-gram row cache | Any | Unknown until the first host step is timed. Splash's documentation sees no more hits from 256 MiB to 2 GiB | `docs/server.md:668-672` |
| A cache of selected K/V blocks | Any | None in this launch: the plan keeps 139,249 tokens in memory, more than the 131,072 of the context | Issue #41 |

**Memory that Splash holds without using it while it generates.** It is larger than the extra GB and it needs no permission, because the footprint does not grow:

| Part | Bytes | Needed only | Experts it could hold |
| --- | ---: | --- | ---: |
| Prompt working memory (prefill arena) | 985,350,144 | While a prompt is read | 578 |
| Vision tower | 901,939,200 | While an image is read | 529 |

An engine for one request never reads a prompt and generates at once. It can keep experts in both places while it generates, drop them when a prompt or an image arrives, and read them back afterwards. Reading 985 MB takes about 0.1 s at the 9.3 GB/s that Splash's documentation measured on an M5 Pro. With the 1.92 GB of a short context the store would grow by 3.8 GB, to 8,848 of the 10,240 experts. The arm `plus3` measures a step in that direction. The [design](https://github.com/ddonofrio/lwie/issues/54) takes the prompt memory this way and leaves the image model's room unused, so that both engines compare with the same room.

## Questions for the device

1. **Does a store 1 GB larger make Splash's cycle shorter?** [Issue #44](https://github.com/ddonofrio/lwie/issues/44) saw 0.86 ms of 25.8 in one pair of runs, below its noise rule. In that pair, with 8 checked rows, the missing experts per cycle fell from 21.1 to 15.5, or 27%.
2. **What do 1.92 GB give,** the room of a short context?
3. **Do wrong guesses delay the reads a block waits for?** [Issue #49](https://github.com/ddonofrio/lwie/issues/49) found that 59% to 82% of the experts Splash reads while generating are wrong guesses. This costs no memory, so it competes with nothing.
4. **Does the wait for the n-gram table leave anything for a larger row cache?**
5. **What does the store pay to hand memory to the K/V cache?**

## Read-ahead in Splash

Splash has no option to turn its read-ahead off. From its source (`runtime/model/ExpertStore.cpp`, `runtime/model/SsdReaders.hpp`):

- During decode each block reads ahead one expert for the next block, the likeliest absent one, in pieces of up to 512 KiB on at most 4 of 32 readers.
- When the next block asks for its experts, no further piece starts. Pieces already started run on **beside** the reads that the block waits for.
- The block waits for a piece in flight only if it needs that expert, or needs its place in the staging area.

A wrong guess can therefore slow a needed read by sharing the SSD, and only while its last pieces finish. The size of that effect is unknown. [`splash_store.py patch`](../../../scripts/splash_store.py) adds a threshold to a separate copy: a guess is read only if its router score leads the best score its row leaves out by a given amount. The replay of issue #49 uses the same rule.

## Runs

`decode-profile` from the copy of Splash of issue #44, with its buffer trace, 512 cycles, temperature 0 and a fixed number of checked rows. With fixed rows, two runs that make the same text go through the same cycles, so they compare cycle by cycle. The log's digest tells whether the text is the same.

| Case | Prompt | Checked rows |
| --- | --- | ---: |
| `code8` | `code` | 8, as issue #44 |
| `code` | `code` | 4, near the launch's mean of 3.5 to 4.6 |
| `new` | `code-new` | 4 |
| `prose` | `prose` | 4 |
| `deep` | `code-100k` | 4 |

| Arm | Store, bytes | Read-ahead |
| --- | ---: | --- |
| `splash` | 11,718,763,792 | As Splash |
| `none` | 11,718,763,792 | Off |
| `lead` | 11,718,763,792 | Lead of at least 0.25 |
| `plus1` | 12,718,763,792 | As Splash |
| `plus2` | 13,638,763,792 | As Splash |
| `plus3` | 14,500,000,000 | As Splash |
| `cache` | 11,718,763,792 | As Splash, with needed reads through the macOS file cache |
| `two`, `four` | 11,718,763,792 | Two and four guesses per block, second round |

The short cases run the first five arms in the order `splash none lead plus1 plus2` and back. `deep` runs `splash plus1 none` and back. `cache` runs twice on `code`. `plus3` runs twice on `code` and on `prose`, last, because Splash itself passes the ceiling with it. It only shows the slope, and the series stops if swap grows by 1 GB. macOS memory pressure is recorded, because Splash uses the file cache only while it is normal.

**The second round** was planned after the first, in the same turn. It asks whether more guesses help, since one did, and lets the stores fill: `longcode` and `longprose` run the prompts of `code` and `prose` for 3,000 cycles.

## Rules fixed before the run

- The first 128 cycles of a run are left out.
- The time of an arm in a case is its mean difference from `splash` over the kept cycles, one for each of the two repeats. The long cases leave out the first 1,500 cycles.
- The noise of a case is the difference between its two `splash` runs.
- **A gain counts** if the cycle is shorter in both repeats of every case and the mean gain over the cases is above the largest noise. If it is shorter in some cases and longer in others, both are reported and the arm is a candidate for those cases only.
- **An open result stays open.** A gain below the noise is not a discard.
- Report the time without GPU work beside the cycle. A store or a read-ahead can only change the cycle through it, so the two should agree.
- A run counts only if its log shows 6,614 slots or fewer in `11175 MiB` for the first three arms, and swap stays level.

## Commands

The prompts, `MODEL_ROOT`, `LAUNCH`, `swap` and `SWAP` are those of the [profile's commands](splash-profile.md#commands). At least 16 GiB of disk must be free. Splash's server and `lwied` are stopped.

```sh
OLD="$HOME/lwie-splash-profile"
COPY="$HOME/lwie-splash-store/src"
OUT="$HOME/lwie-splash-store/out"
mkdir -p "$OUT"
cp -Rc "$OLD/src" "$COPY"
python3 -B scripts/splash_store.py patch "$COPY"
make -C "$COPY" -j10 build/splash.metallib build/host-step.metallib build/engine-tests/decode-profile
# run CASE ARM REPEAT PROMPT TOKENS ROWS CYCLES [ANSWER_TOKENS]
run() {
  store=11718763792; lead=; cache=; depth=
  case $2 in none) lead=inf;; lead) lead=0.25;; plus1) store=12718763792;; plus2) store=13638763792;; plus3) store=14500000000;; cache) cache=1;; two) depth=2;; four) depth=4;; esac
  name="$OUT/$1.$2.$3"
  sysctl -n kern.memorystatus_vm_pressure_level vm.swapusage > "$name.before"
  ( export LWIE_BUFFER_TRACE="$name.trace"
    [ -z "$lead" ] || export LWIE_READ_AHEAD_LEAD=$lead
    [ -z "$depth" ] || export LWIE_READ_AHEAD_DEPTH=$depth
    [ -z "$cache" ] || export LWIE_EXPERT_FILE_CACHE=1
    "$COPY/build/engine-tests/decode-profile" "$COPY/build/splash.metallib" "$MODEL_ROOT" $LAUNCH \
      --expert-memory $store --prompt "$OLD/out/$4.ids" --prompt-tokens $5 --step-rows $6 --cycles $7 \
      --answer-tokens ${8:-2048} --attribute off --step-log on > "$name.log" 2> "$name.err" ) || { echo "$name failed"; return 1; }
  sysctl -n kern.memorystatus_vm_pressure_level vm.swapusage > "$name.after"
  [ $(($(swap) - SWAP)) -lt 1000 ] || { echo "swap grew after $name"; return 1; }
}
both() { n=1; for order in "$2" "$3"; do for arm in $order; do run $1 $arm $n $4 $5 $6 $7 $8 || return 1; done; n=2; done; }
UP="splash none lead plus1 plus2"; DOWN="plus2 plus1 lead none splash"
both code8 "$UP" "$DOWN" code 1024 8 512
both code "$UP cache" "cache $DOWN" code 1024 4 512
both new "$UP" "$DOWN" code-new 1024 4 512
both prose "$UP" "$DOWN" prose 1024 4 512
both deep "splash plus1 none" "none plus1 splash" code-100k 101000 4 320
both code plus3 plus3 code 1024 4 512
both prose plus3 plus3 prose 1024 4 512
python3 -B scripts/splash_store.py compare "$OUT"
# The second round, in a folder of its own.
OUT="$HOME/lwie-splash-store/out2"; mkdir -p "$OUT"; SWAP=$(swap)
both code "splash two four" "four two splash" code 1024 4 512
both new "splash two four" "four two splash" code-new 1024 4 512
both prose "splash two four" "four two splash" prose 1024 4 512
both longprose "splash plus1 plus2" "plus2 plus1 splash" prose 1024 4 3000 12288
both longcode "splash plus1 plus2" "plus2 plus1 splash" code 1024 4 3000 12288
python3 -B scripts/splash_store.py compare "$OUT"
python3 -B scripts/splash_store.py compare "$OUT" --skip 1500  # Read only the long cases.
swiftc -O modules/apple-m5-pro/qwen4/compute/tests/store_handback.swift -o "$OUT/store_handback" && "$OUT/store_handback"
```

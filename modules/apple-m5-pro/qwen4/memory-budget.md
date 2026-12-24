# Where one more GB goes

[Back to the module](README.md) · Journal entry [QWEN4-24](../../../.agents/investigations/qwen4-24.md) · [Issue #53](https://github.com/ddonofrio/lwie/issues/53)

LWIE may use up to 1 GB more than Splash. This note asks where that memory gains the most tokens per second. **It holds the plan. The device runs are pending.** GB is 10⁹ bytes and GiB is 2³⁰. Splash is read at `4250b8664936b2cfb21d556bea517c9dfe1961a8`.

## The budget

The ceiling is 20.03 GB of process footprint while system swap stays level, as recorded in [issue #42](https://github.com/ddonofrio/lwie/issues/42).

| Context | Splash's peak | Room for LWIE |
| --- | ---: | ---: |
| Short | 18.11 GB | 1.92 GB |
| 32,000 tokens | 18.28 GB | 1.75 GB |
| 100,000 tokens | 19.03 GB | 1.00 GB |

The room is larger in a short context because the K/V cache is still small. One expert takes 1,703,936 bytes, as much as the K/V of 154 tokens. 1 GB holds 587 experts, 1.92 GB holds 1,127 and 1 GiB holds 630.

## Candidates before the device runs

These are estimates from other records. The runs below replace the first two rows.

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

An engine for one request never reads a prompt and generates at once. It can keep experts in both places while it generates, drop them when a prompt or an image arrives, and read them back afterwards. Reading 985 MB takes about 0.1 s at the 9.3 GB/s that Splash's documentation measured on an M5 Pro. With the 1.92 GB of a short context the store would grow by 3.8 GB, to 8,848 of the 10,240 experts. The arm `plus3` measures a step in that direction.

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

The short cases run the first five arms in the order `splash none lead plus1 plus2` and back. `deep` runs `splash plus1 none` and back. `cache` runs twice on `code`. `plus3` runs twice on `code` and on `prose`, last, because Splash itself passes the ceiling with it. It only shows the slope, and the series stops if swap grows by 1 GB. macOS memory pressure is recorded, because Splash uses the file cache only while it is normal.

## Rules fixed before the run

- The first 128 cycles of a run are left out.
- The time of an arm in a case is its mean difference from `splash` over the kept cycles, one for each of the two repeats.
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
# run CASE ARM REPEAT PROMPT TOKENS ROWS CYCLES
run() {
  store=11718763792; lead=; cache=
  case $2 in none) lead=inf;; lead) lead=0.25;; plus1) store=12718763792;; plus2) store=13638763792;; plus3) store=14500000000;; cache) cache=1;; esac
  name="$OUT/$1.$2.$3"
  sysctl -n kern.memorystatus_vm_pressure_level vm.swapusage > "$name.before"
  ( export LWIE_BUFFER_TRACE="$name.trace"
    [ -z "$lead" ] || export LWIE_READ_AHEAD_LEAD=$lead
    [ -z "$cache" ] || export LWIE_EXPERT_FILE_CACHE=1
    "$COPY/build/engine-tests/decode-profile" "$COPY/build/splash.metallib" "$MODEL_ROOT" $LAUNCH \
      --expert-memory $store --prompt "$OLD/out/$4.ids" --prompt-tokens $5 --step-rows $6 --cycles $7 \
      --answer-tokens 2048 --attribute off --step-log on > "$name.log" 2> "$name.err" ) || { echo "$name failed"; return 1; }
  sysctl -n kern.memorystatus_vm_pressure_level vm.swapusage > "$name.after"
  [ $(($(swap) - SWAP)) -lt 1000 ] || { echo "swap grew after $name"; return 1; }
}
both() { n=1; for order in "$2" "$3"; do for arm in $order; do run $1 $arm $n $4 $5 $6 $7 || return 1; done; n=2; done; }
UP="splash none lead plus1 plus2"; DOWN="plus2 plus1 lead none splash"
both code8 "$UP" "$DOWN" code 1024 8 512
both code "$UP cache" "cache $DOWN" code 1024 4 512
both new "$UP" "$DOWN" code-new 1024 4 512
both prose "$UP" "$DOWN" prose 1024 4 512
both deep "splash plus1 none" "none plus1 splash" code-100k 101000 4 320
both code plus3 plus3 code 1024 4 512
both prose plus3 plus3 prose 1024 4 512
python3 -B scripts/splash_store.py compare "$OUT"
swiftc -O modules/apple-m5-pro/qwen4/compute/tests/store_handback.swift -o "$OUT/store_handback" && "$OUT/store_handback"
```

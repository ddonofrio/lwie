# Compare Qwen4 with Splash's predictions

LWIE has to reproduce Splash with 98% fidelity on Qwen4-35B-A3B. Splash's server returns text only, and its replies differ from run to run in the maintainer's launch. This protocol therefore compares predictions: both engines read the same fixed texts, and each position counts what they expect next. The investigation is [QWEN4-11](../.agents/investigations/qwen4-11.md), from [issue #43](https://github.com/ddonofrio/lwie/issues/43).

## The rule

[fidelity.py](fidelity.py) reports two counts for every comparison. LWIE passes when **either** reaches its mark over at least 4,096 positions, half code and half prose. The mark is 98% of Splash's agreement with itself: 94.5% for `same_top` and 95.1% for `overlap`. Splash agrees with itself on 96.4% and 97.0% when it reads the same text by another route, so a plain 98% would reject Splash. The [reference report](results/qwen4-splash-baseline/reference.md) holds the evidence, and [own.json](results/qwen4-splash-baseline/reference/own.json) the exact figures.

| Count | What it measures |
| --- | --- |
| `same_top` | The share of positions where both engines have the same most likely next token |
| `overlap` | The mean, over the positions, of the probability that both engines share. It uses the odds the launch draws from: temperature 1.0, then the 20 most likely tokens, then the fewest of them whose share passes 0.95 |

The tool sums the odds in FP64 and Splash's sampler in FP32, so a token exactly at the 0.95 limit can fall on either side. That touches single positions and leaves the mean as it is.

The maintainer asked for the most lenient way of counting, and approved the relative mark on 24 December 2026. That either count is enough is the project's reading of that request. The report also gives the KL divergence of the candidate from the reference, each kind and text apart, and the first position where the first choice differs.

## Write a dump that the tool accepts

Both tools read the layout of Splash's [`logit_compare.py`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/dev/benchmarks/logit_compare.py).

| File | Content |
| --- | --- |
| `sequences.txt` | One token sequence per line, its IDs separated by spaces |
| `records.txt` | One scored prefix per line: the index of its sequence, from 0, and its length in tokens |
| `logits.f32` | One row per record, in record order: the logits after the prefix over the whole vocabulary of 248,320, as little-endian FP32 |

A prefix of length `p` predicts the ID at index `p`. Run the engine on `sequences.txt` of the prepared texts and score every prefix from the prompt's length on. The candidate can hold more prefixes, in any order. Write one dump with every sequence, or one folder per text named as in `texts.json`.

```sh
python benchmarks/fidelity.py compare REFERENCE CANDIDATE \
  --own benchmarks/results/qwen4-splash-baseline/reference/own.json
```

The command prints JSON with the plain figures and the marks. It returns 0 when the candidate passes and 1 when it fails. Without `--own` the mark is a plain 98%.

Read the text as the reference does: prefill the prompt and decode the reply.

`--base DUMP` puts the rows of another dump in the place of the reference's, at the same positions. It shows how far two ways to run one engine are from each other, such as passes of 1 and of 8 tokens. `--differences FILE` lists every position whose first choice differs, with both tokens and the scores that each dump gives them.

`python benchmarks/fidelity.py choices REFERENCE choices.txt` writes the 20 likeliest tokens after every prefix. A replay of recorded passes takes the tokens of its refused rows from them.

## Capture the reference

This needs the Mac that holds the model. Use the Python environment of the Splash checkout, which has NumPy and the tokenizer library. Capture with no model loaded elsewhere.

1. Build the tool and its kernels in the Splash checkout.

   ```sh
   make -C "$SPLASH/src" build/engine-tests/teacher-logits build/splash.metallib
   ```

2. Write the recorded replies of the [baseline](https://github.com/ddonofrio/lwie/issues/42) to `visits.json`. Each entry has `name`, `kind` (`code` or `prose`), `messages` as sent, `reasoning` and `content` as received, `finish_reason`, `prompt_tokens` and `completion_tokens`. `MODEL_ROOT` is the folder that the launch passes to `serve-native`.

   ```sh
   python benchmarks/fidelity.py texts visits.json TEXTS --splash-source "$SPLASH/src" --model-root "$MODEL_ROOT"
   ```

   Splash's own code renders and encodes each prompt, and the step stops if the count differs from the server's. If the replies hold fewer than 2,048 tokens of a kind, add another recorded reply of that kind.

3. Capture the reference. Splash prefills the prompt and decodes the whole reply, as it does when it serves.

   ```sh
   python benchmarks/fidelity.py capture TEXTS REFERENCE \
     --binary "$SPLASH/src/build/engine-tests/teacher-logits" \
     --metallib "$SPLASH/src/build/splash.metallib" --model-root "$MODEL_ROOT"
   ```

   One run of 4,096 positions takes 4.1 GB, and 1.1 GB more while it works. The command refuses to start if the disk would keep less than 3 GB free. `--captures` accepts texts of at most 2,057 tokens, because Splash's tool captures only a prefill that fits one command.

4. Capture the hidden rows and Splash's other route in one more run: the same command with another folder and `--window-rows 256 --captures`.

5. Compare the second run with the reference, without `--own`, and keep the report as `own.json`.

A window of 1,024 positions holds about 1 GB of logits in memory. With `--window-rows 256` it takes 250 MB, and every window starts with a new prefill of all the text before it. The runtime options are fixed in the script and equal the launch's: int8 K/V, FP32 states, BF16 activations and original weights. Each text's folder keeps the exact command, the log and the digests in `capture.json`.

`captures.f32` holds the hidden rows that the draft reads, after layers 19, 23, 27, 31 and 35: for each position, five rows of 2,048 FP32 values in that order. They cover every position of the text except the last ten. For this model a row is the mix that the next block reads, as [`Qwen4Exp.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4Exp.hpp) describes.

## Noise of the reference

Repeat the capture into other folders and compare each with the first.

- **Repeat.** The same command again. Splash 1.9.1 repeats itself bit for bit.
- **Other windows.** `--window-rows 256` or `128`. More of the text passes through the prompt path, so it shows how much Splash's two paths differ.

The first window row and the last row of the window before predict the same token through both paths. `joins` in `capture.json` compares them. The report's `reference_top_is_next` is the share of positions where the text continues with Splash's most likely token.

To save disk space, delete the logits of a repeat after its comparison and keep its report and digests.

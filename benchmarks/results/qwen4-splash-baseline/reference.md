# Splash's predictions as the fidelity reference

Captured on 24 December 2026 for [issue #43](https://github.com/ddonofrio/lwie/issues/43), with Splash 1.9.1 on a Mac mini with Apple M5 Pro and 24 GiB. The [protocol](../../qwen4-fidelity.md) explains the counts and the capture. The [investigation](../../../.agents/investigations/qwen4-11.md) holds the prediction written before it.

## Read first

**Splash disagrees with itself on more than 2% of the positions when it reads the same text by another route.** A plain 98% would reject Splash itself, so the pass mark is 98% of its agreement with itself. The maintainer approved that mark on 24 December 2026.

| Count | Splash against itself | LWIE passes from |
| --- | ---: | ---: |
| Same first choice | 96.44% | **94.51%** |
| Shared odds | 97.01% | **95.07%** |

Either count is enough. Every report shows the plain figures and the marks together.

## The reference

Splash prefills the prompt and decodes the whole reply, as it does when it serves. The four texts are greedy replies of the [baseline](https://github.com/ddonofrio/lwie/issues/42). Each is the first measured one of its prompt that encodes to at least 1,024 tokens. One reply was passed over by this rule, because it encodes to 1,023.

| Text | Kind | Prompt | Reply | SHA-256 of `logits.f32` |
| --- | --- | ---: | ---: | --- |
| `g-code` | code | 49 | 1,024 | `af05d3d98fae9dda9d2feddfdd45a9c9264498323321f7ec489775ead760e509` |
| `g-code-new` | code | 38 | 1,024 | `afee4411e4a0d13db019bf1881746cc93246ba4d4883f853d7cc46436121b673` |
| `g-prose` | prose | 42 | 1,024 | `da2f6e44247ea69124fa50a8ee62720ed099eb78df613affbe4bda2cf9cf7442` |
| `g-prose-new` | prose | 43 | 1,024 | `ef6133afa3227d4bcb97ec0b4f896aebfb1cbe9cb3059c180ee03e6d45f8cb58` |

[`sequences.txt`](reference/sequences.txt) holds the token IDs, one text per line in the order of [`texts.json`](reference/texts.json). The logits stay on the Mac, in `.build/qwen4-fidelity-evidence/run-4` of the LWIE checkout.

The hidden rows come from another capture, `run-1`, which prefills almost the whole text at once.

| Text | SHA-256 of `captures.f32` |
| --- | --- |
| `g-code` | `c7ec476174c67615a6694b2381821a149f018d432199162cef76dd118b5888be` |
| `g-code-new` | `f625b98cca7826645a3d05dbc070a5ea13e61ccd301a54c4d7c5272adb587efe` |
| `g-prose` | `7a9e051cd448db354bdeef43239e07fbd73875272f8b6425c142313bfb7b5e0c` |
| `g-prose-new` | `3d6acb609eec0decff7e189a3f9e9aad511c9c79f16612b1e43f9d999a235ca8` |

## Noise of the reference

All rows compare Splash with Splash over the same 4,096 positions.

| Reference | Candidate | Same first choice | Shared odds | Mean KL | Report |
| --- | --- | ---: | ---: | ---: | --- |
| New prefill every 256 | The same command again | 100% | 100% | 0 | [repeat](reference/repeat.json) |
| Whole reply decoded | New prefill every 256 | 96.44% | 97.01% | 0.0193 | [own](reference/own.json) |
| Whole reply decoded | New prefill every 128 | 95.80% | 96.49% | 0.0231 | [windows-128](reference/windows-128.json) |
| Whole reply decoded | The same with BF16 K/V | 96.07% | 96.45% | 0.0195 | [bf16](reference/bf16.json) |
| Whole reply decoded, BF16 K/V | New prefill every 128, BF16 K/V | 96.41% | 96.61% | 0.0190 | [bf16-windows-128](reference/bf16-windows-128.json) |

- **The repeat is exact.** Every logit and every hidden row has the same bits. Splash's `logit_compare.py` agrees: no divergence in any text.
- **The route changes the result.** A new prefill replaces the state that decoding had built. Before the first new prefill every row is identical, and after it none is.
- **The figures of the second and third rows include those identical rows.** Counting only the 3,072 positions after the first new prefill at 256 tokens, the first choice agrees at 95.25% and the odds at 96.02%. The pass mark uses the table's figures, over all positions.
- **Prose differs more than code.** With a new prefill every 256 tokens, code agrees at 98.3% and prose at 94.6%.
- **Most changes are near ties.** Where the first choice changes, the median gap between Splash's two best tokens is 0.22, against 3.74 over the same 3,072 positions. The largest gap that changed is 2.71.
- **The difference persists.** It shows no steady fall or rise with the distance from the new prefill.
- **Int8 K/V is not the main cause.** With BF16 K/V the two routes differ by about as much. The cause was not isolated.
- **Three different changes cost about the same.** A new prefill, another K/V format, and a new prefill in BF16 each change about 4% of the first choices. This suggests that many positions are so close to a tie that any small change flips them. The next point supports it, but does not prove it.
- **The FP32 model of [issue #48](https://github.com/ddonofrio/lwie/issues/48) is about as far from both routes.** Over the same 4,096 positions, that work reports 95.80% of the first choices and 96.14% of the odds against the whole reply decoded, and 96.02% and 96.23% against a new prefill every 256. Neither route is clearly the better reference, and the FP32 model passes the mark. That work also reports that changes of rounding size inside its own model move its layers and first choices as far as Splash is from it. It found no sign of a wrong formula, but it cannot exclude an error as small as the rounding.
- **The served reply agrees with its own reference at 95.6%.** That is the share of positions where the text's next token is Splash's first choice. The server had written these texts at temperature 0.

## What this limits

- The mark comes from one pair of routes on four texts. Another pair moves it by up to about 0.6 points, as the table shows.
- The four texts agree with themselves on between 93.7% and 98.8% of the first choices. With that spread, the mark is uncertain by about one point, more than 4,096 independent positions would suggest.
- The mark counts the identical first quarter of each reply. That makes it stricter than one taken over the other 3,072 positions, which would be 93.35% of the first choices.
- LWIE errors of the size of Splash's own noise pass unseen. The hidden rows and the exact model of [issue #48](https://github.com/ddonofrio/lwie/issues/48) look for wrong formulas.
- The texts have about 1,070 tokens. The sparse selection of attention blocks starts beyond 2,048, so this reference does not exercise it.

## Commands and identities

`E` names the evidence folder, `SPLASH` the Splash checkout and `MODEL_ROOT` the folder that the launch passes to `serve-native`.

```sh
python benchmarks/fidelity.py texts $E/visits.json $E/texts --splash-source "$SPLASH/src" --model-root "$MODEL_ROOT"
python benchmarks/fidelity.py capture $E/texts $E/run-4 --window-rows 1024 --binary ... --metallib ... --model-root "$MODEL_ROOT"
python benchmarks/fidelity.py capture $E/texts $E/run-1 --window-rows 256 --captures --binary ... --metallib ... --model-root "$MODEL_ROOT"
python benchmarks/fidelity.py compare $E/run-4 $E/run-1
```

`run-4` passes `--window 1072:1024` for `g-code`. All runs use `--kv-format int8 --state-format fp32 --activations bf16 --weights original --expert-memory auto --ple-memory auto`. The two BF16 runs change the first option only.

| Item | Value |
| --- | --- |
| Splash | 1.9.1, commit `4250b8664936b2cfb21d556bea517c9dfe1961a8`, clean before and after |
| `teacher-logits` | SHA-256 `c4411da35f93384820dee1d3eb3e8991c222b46d36a703b5c3fefdc7bd657b70`, built for this capture |
| `splash.metallib` | SHA-256 `75f10d6148205cfb5d7ebf2e5892381ac0dd4b97cca5fdffad30824882a4760f`, already up to date |
| Model root | `.resolved/2f199c0c85f48bcd8c0654d2682fa4a14c53c92b90126d301818b5f7d7678a39` |
| Tool | `fidelity.py` at `7764acc`, Python 3.13.17, NumPy 2.5.2, transformers 5.15.1 |
| Machine | macOS 27.2.1 (26B131), mains power, no other inference process |
| Time | 35 to 45 seconds per capture of the four texts |
| Memory | Free memory fell to 7% in `run-4`, and swap in use rose from 255 MB to at most 595 MB over the session |

The logits of the repeats were deleted after their comparison to free the disk. The reports above and their digests in `capture.json` remain.

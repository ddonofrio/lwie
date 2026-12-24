# Compare draft models on Qwen4

An engine emits several tokens per pass when a cheap draft guesses the next ones and the target checks them together. This protocol measures how many guesses each draft of Qwen4-35B-A3B gets kept, on the same recorded text. It does not run either draft inside an engine. The investigation is [QWEN4-16](../.agents/investigations/qwen4-16.md), from [issue #50](https://github.com/ddonofrio/lwie/issues/50). The [note on the prediction block](../modules/apple-m5-pro/qwen4/prediction-block.md) has the cost of a guess and will have the results.

## What is counted

A **start** is a number of known tokens. The target has read all of them but the last. A draft of depth `D` guesses the next `D` tokens, and the target checks them in one pass. A pass that keeps `k` guesses emits `k + 1` tokens, because the target always adds one of its own. **Tokens per pass** is therefore one plus the kept guesses.

Three points decide whether the figure is right.

- **Sampled text.** The launch samples at temperature 1.0, top_k 20 and top_p 0.95. A guess `x` is kept with probability `min(1, p(x) / q(x))`, for the target's odds `p` and the draft's odds `q`. The chance that the target emits `x` as a kept guess is then `min(p(x), q(x))`. The text already says which token was emitted, so the chance that it was a kept guess is `min(1, q(x) / p(x))`. This needs one record of the text and no new samples. It holds only on tokens that the target sampled itself, so the prompt is left out.
- **Passes, not positions.** Most positions never begin a pass. An average over all of them can be far too high, when easy and hard stretches alternate, or too low, when passes begin right after each refusal. The tool follows the passes along the text: each one begins where the one before ended, with the probability of ending there.
- **Greedy text.** At temperature 0 a guess is kept when it is the target's first choice. That needs replies generated at temperature 0. On sampled text use the sampled rule.

The tests run a small speculative decoder over every possible text and get the same number of passes at every position. They also enumerate every draw of the acceptance rule.

## More than one guess per level

The target can check several candidates for the same position. The tool scores every tree with one to three children per level, never widening, up to 16 checked rows. In a tree each guess gets its own children. In a tree with `leaves`, only the first guess of each level does. Leaves cost the target a row and a chained draft nothing, so they suit the prediction block. For several children the rule is the one Splash uses: test them in the order drawn, and after a refusal continue with what is left of `p` and `q`.

Splash allows up to four children per guess. `--children 4` scores those trees too.

Splash shapes its tree in each cycle by its estimates, and adds guesses copied from earlier text. The tool does neither, so its figure for DFlash2 is not Splash's served rate. The served rate is a check of its size.

## Records

| File | Content |
| --- | --- |
| Texts | The folder of [`fidelity.py texts`](qwen4-fidelity.md): `texts.json` and one `.u32` file of token IDs per text |
| Target | `sequences.txt` and either `top20.tsv` or `logits.f32` with `records.txt`. One folder, or one per text beside `texts.json` |
| Draft | `sequences.txt` and `draft-top20.tsv` |

`top20.tsv` holds a sequence number, a prefix length and the 20 best `token:score` columns for the token after the prefix. `draft-top20.tsv` holds a sequence number, a start, a level from 1 and its best `token:score` columns, best first. That line guesses the token at index `start + level - 1`. Each draft reads the text's own tokens up to there, and rows of the target only for the tokens before the start's last one. A draft needs a line for every start from the second reply token on, without gaps.

Two programs write drafts:

- The scalar reference of [issue #48](https://github.com/ddonofrio/lwie/issues/48) writes the prediction block's guesses.
- [dflash.py](dflash.py) writes DFlash2's. It computes Splash's draft from its BF16 weights in FP32, over the target rows that Splash captured.

```sh
python -m pip install gguf==0.19.0
python benchmarks/dflash.py MODEL-00001-of-00002.gguf DRAFT_FOLDER TEXTS CAPTURES DFLASH2
```

`gguf` reads the target's embedding and head. By default the tool rounds the draft's matrices to 4 bits as Splash does when it loads them. `--stored` skips that. It keeps activations in FP32, where Splash uses BF16. The [test values](tests/fixtures/dflash/generate.py) come from Splash's own reference in Python and from MLX's quantizer. That reference has no causal attention, which this draft uses, so the mask and the 2,048-token window are tested separately.

[check_dflash.py](check_dflash.py) compares it with Splash's own draft. Run `teacher-logits` with `--draft yes`, one `--window END:8` per start to check and `--captured-rows` with the text's `captures.f32`, so that both read the same rows. Each window writes the candidates after token `END - 8`:

```sh
python benchmarks/check_dflash.py DFLASH2 TEXTS/NAME.u32 PREFIX-*.draft.json
```

[wrong_guesses.py](wrong_guesses.py) takes the arguments of `dflash.py` and writes a file of sequences instead. Each one leaves a text with seven guesses that begin with a wrong one. [Issue #49](https://github.com/ddonofrio/lwie/issues/49) compares the experts of those rows with the experts of accepted rows.

## Score

```sh
python benchmarks/drafts.py best TARGET
python benchmarks/drafts.py score TEXTS TARGET block=BLOCK dflash2=DFLASH2
```

`best` keeps the 20 best tokens of each row, so the logits can be deleted. Use `--rule greedy` for replies generated at temperature 0 and `--only` to choose texts.

The sampled rule is right for any odds the draft uses, so each draft can have its own cuts. By default the tool cuts them at top_p 0.95, like the target's. Splash does not cut its draft: `q` is the softmax of the 16 candidates at the request's temperature. Compare with its served rate using `--draft-top-p dflash2=1`. To compare the drafts, score each one at several values, such as 0.9, 0.95 and 1, and report each at its best:

```sh
python benchmarks/drafts.py score TEXTS TARGET block=BLOCK dflash2=DFLASH2 --draft-top-p block=0.95 dflash2=1
```

| Field | Meaning |
| --- | --- |
| `odds` | The cuts applied to the draft's odds |
| `levels` | For each depth, the share of starts whose guesses are all kept up to there, and the share kept once the one before was |
| `chain` | Tokens per pass with one guess per level at full depth, with a 95% interval |
| `groups` | The same for code and prose, reasoning and answer, by where each pass begins |
| `trees` | The best tree for each number of checked rows, with the rows a chained draft computes |
| `comparison` | The gain of the second draft over the first with its interval, and the most that switching between both could gain |
| `outside_target` | The share of tokens that the target would not have emitted under the rule. Read the result only if it is close to zero |

[combined_drafts.py](combined_drafts.py) scores a first guess that comes from another draft than the later ones, with `TEXTS TARGET BLOCK DFLASH2`. It joins the two in six ways and compares each with DFlash2 alone on the same tree. Where the second draft adds a second first guess, `checked` counts its row only where the two differ.

The intervals resample blocks of 128 tokens. They cover the texts measured, not other kinds of text. `most_gain_of_switching` chooses with knowledge of the text to come. If it is small, no rule for switching is worth building. If it is large, a real rule still has to be found.

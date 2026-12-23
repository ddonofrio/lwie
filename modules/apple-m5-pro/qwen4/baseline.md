# Qwen4-35B-A3B · target and baseline

[Back to the Qwen4 design](README.md)

LWIE serves this model with the settings of the maintainer's Splash launch and is compared with that launch on the same Mac mini. This note fixes the settings, the fidelity contract and the measurement of the baseline. **The protocol is written here and run later, when the device is free.**

## Reference configuration

Read on 2026-12-23 from the launch script and its notes on the device, `serve.sh` and `CONFIGURACION.md` in the maintainer's Splash folder. The baseline run records them again.

| Setting | Value |
| --- | --- |
| Engine | Splash 1.9.1 built from `4250b866` |
| Model file | `unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS`: two GGUF files of 20,516,282,464 and 11,520,258,240 bytes |
| Context capacity | 131,072 positions, one request at a time |
| Key/value cache | int8, symmetric, one float32 scale per 256 elements, pages of 32 tokens |
| Cached states | int8. Recurrent state FP32. Activations BF16. Weights as stored |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2`, BF16, 790 MB, blocks of 8: 1 anchor and 7 proposals |
| Images | On, projector `mmproj-F16` |
| Reasoning effort | High |
| Sampling | Temperature 1.0, `top_p` 0.95, `top_k` 20, `min_p` 0, presence penalty 0, repetition penalty 1.0 |
| Verify rows, expert memory, SSD cache | Automatic |

The launch log reports **6,614 of 10,240 routed experts in memory, 64%.**

| Recorded rate, not measured again | Tokens/s |
| --- | ---: |
| Images on, code | 103.9 and 110.3 |
| Images off, code | 101 to 119 |
| Images off, prose | 96 to 105 |
| Images off, reasoning off, 32K capacity, temperature 0 | 167 |

Replies of 1,024 tokens after short prompts. The last row shows how much the serving settings cost Splash: about 60 tokens/s separate its best case from the launch.

## Fidelity contract

**LWIE chooses the same first-ranked token as Splash at 98% or more of positions, while both engines read the same text.**

Sampling at temperature 1.0 makes two runs of one engine produce different text, so the count is taken position by position on a text both engines read.

1. Splash generates the reference text at temperature 0 with the other settings of the launch. At temperature 0 every token it emits is its first-ranked token after the text before it.
2. LWIE reads the same prompt and the same reference text as forced input and records its first-ranked token at every position.
3. The agreement is the share of positions where the two tokens are equal.

| Field | Value |
| --- | --- |
| Positions | 4,096 or more, in replies of 1,024 tokens |
| Texts | Half code, half prose, reasoning high |
| Floor | 98.0% over all positions, and reported per text |
| Noise of the reference | Splash chooses how many draft rows to verify by itself, and its output can then differ between two runs of one request. Run each Splash reference twice and report the first position where the two differ. Count agreement only on text one Splash run produced |

The key/value cache and the cached states are part of Splash's arithmetic. A design that stores them in another format states its expected effect on this count.

Every kernel also has an exact control inside LWIE: a scalar reference with a fixed order of sums. Kernels, the expert store and speculation are compared with it bit for bit. The 98% applies between engines.

## Baseline protocol

Journal entry [QWEN4-02](../../../.agents/investigations/qwen4-02.md).

| Field | Content |
| --- | --- |
| Device state | Mac mini M5 Pro, 24 GiB, mains power, other heavy work stopped. Record free memory, memory pressure, thermal state and the GPU's recommended working set |
| Engine | The launch script unchanged. Record the script, the Splash build and both file digests |
| Requests | Four frozen prompts: two code and two prose, short, reasoning high, 1,024 output tokens. One long prompt of 100,000 tokens for the time to the first token |
| Series L | The launch settings as they are. This is the number to beat |
| Series G | Temperature 0, the rest as launched. Fixed text, so the rate compares across runs and the text serves the fidelity count |
| Series P | Series G with drafting off. It separates the plain step from speculation |
| Metrics | Prompt time, time to first token, generation rate over `N − 1` intervals, request time, peak memory, as the [research method](../../research.md#5-confirm-the-whole-path) defines them |
| Splash counters | From `/status` after each visit: experts in memory, expert hits and misses, bytes read from the SSD, n-gram rows read, draft blocks, proposals and accepted tokens, verify rows |

The counters matter as much as the rate. They say how often an expert is missing, what a miss costs and how many proposals survive. [Each place to look](opportunities.md) is priced from them.

### Noise and number of runs

1. **Pilot, A/A.** One warm-up visit, then 8 visits of each short prompt in each series, in one process. Compute the median rate and the spread per prompt and series.
2. **Process effect.** Repeat the pilot in a second process after a full unload. If the two medians differ by more than the spread inside a process, a visit is one process load, and the counts below are process loads.
3. **Resolution.** The comparison has to resolve a difference `d` between the engines. Start with `d` = 2 tokens/s. The noise budget is `d / 5`, as the research method requires.
4. **Run count.** With pilot standard deviation `s`, the count per prompt and series is `n = ceil((2 s / (d / 5))²)`, at least 8. If `n` exceeds 64, improve the instrument first: longer replies, fixed text from series G, a quieter device.
5. **Series L varies in text.** Different text accepts a different share of proposals. Report series L as the median over `n` visits with its range, and keep the per-visit accepted share beside each rate.

### Comparing the engines later

The two engines cannot stay loaded together in 24 GiB. Alternate full loads in mirrored order, `ABBA` then `BAAB`, with equal warm-ups, and report load time apart. LWIE claims the goal when series L and series G both show a higher median rate, the direction repeats in every pair and the noise fits the budget.

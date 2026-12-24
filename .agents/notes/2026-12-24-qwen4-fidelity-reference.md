# Freeze the fidelity reference for Qwen4

The [reference](../../benchmarks/results/qwen4-splash-baseline/reference.md) that [issue #43](https://github.com/ddonofrio/lwie/issues/43) asked for exists: Splash's logits over 4,096 positions, half code and half prose, with its noise. The investigation is [QWEN4-11](../investigations/qwen4-11.md).

## Decisions

- **The serving route is the reference.** Splash prefills the prompt and decodes the whole reply. The capture's default is now one window of 1,024 positions. The [first design](2026-12-24-qwen4-fidelity-tool.md) used 256 to save memory, and the capture showed that each new prefill changes the predictions.
- **The mark is relative.** Splash agrees with itself on 96.4% of the first choices and 97.0% of the odds between two routes. LWIE passes at 98% of either figure. The maintainer approved it, with the plain figures always reported.
- **`--own` carries the mark.** `compare` reads it from the committed report, so the rule needs no constant in the code. Without the option the mark stays a plain 98%.

## Validation

Two new tests cover the relative mark and the option. The capture, its repeat and the comparisons ran on the Mac.

The review of PR 71 added two limits to the report: the mark is uncertain by about one point, because the texts differ among themselves, and it is stricter than a mark over the positions that can differ. It also offered a hypothesis for the 4%: near ties that any small change flips. The FP32 model of issue #48 then scored about the same against both routes, which fits it. Changes of rounding size inside that model move it as far as Splash is from it.

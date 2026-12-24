# QWEN4-39 · Does the plain step give Splash's predictions, and in what time?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, one token a pass, up to 1,250 tokens · **Opened.** 2026-12-24

## Reason

[Issue #87](https://github.com/ddonofrio/lwie/issues/87), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). The pieces have each been compared with the reference alone. This is the first point where the whole model can be set beside Splash.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A plain step of Splash takes 15.4 ms, and 13.73 ms as one command without host steps, with 863 dispatches ([profile](../../modules/apple-m5-pro/qwen4/splash-profile.md)) |
| Mechanism | The step reads about 2.61 GB, which take 8.5 ms at 307 GB/s. The rest is waits between dependent dispatches, handoffs to the host and missing experts. LWIE has 442 to 482 dispatches with work, no handoff and more experts in memory. Competing explanation: the waits cost by their number, and LWIE has about as many as Splash (411 against 492 in the dense part), so the time hardly moves |
| Prediction | Both counts of the fidelity tool pass. With the experts in memory the device takes 10 to 12.5 ms. The two forms of the start differ by less than 0.3 ms |
| Limit of the gain | 8.5 ms, the read of the weights |
| Control | Splash's recorded predictions and times. The scalar reference with int8 keys and values. The first arm repeated |
| Inputs | The four texts of [the frozen reference](../../benchmarks/results/qwen4-splash-baseline/reference.md), 1,062 to 1,073 tokens. Times on the first of them, a code text, and the third, a prose text, from token 850 on |
| Invariants | Equal bits in every form of a step but `patience`, and with every expert missing or in memory. Process memory below 20.03 GB and level swap |
| Falsifier | Neither count reaches its mark, or the step with every expert in memory takes 13.73 ms or more |
| Measurement | 200 steps a reading. The arms take turns from step to step, and in a round every arm runs every token. Three rounds for each case, so the equal arms give six medians. Medians of the time from the call to the result, of the device's part of it and of the n-gram fetch, with the experts read and the waits for them |
| Decision | The fidelity gate decides whether the engine is right. The fastest form becomes the default if its median lies outside the range of the equal arms in every round. That is less strict than the issue's five times the noise, which could throw away a gain of a tenth of a millisecond. A step slower than Splash's keeps the work and moves the question to where the time goes |

The arms:

| Arm | Question |
| --- | --- |
| Early start | Does the device start sooner if block 0 goes ahead of the encoding and of the n-gram rows? Their fetch alone takes a median of 0.08 ms for one token ([QWEN4-37](qwen4-37.md)) and runs beside the encoding, so the encoding may be what the device waits for |
| State written in every step, and after 16 rows | How many rows should wait on the tape? The default is 4, which [QWEN4-48](qwen4-48.md) measured with the kernel alone |
| Host step | What does the wait inside the pass save against Splash's way? [QWEN4-36](qwen4-36.md) asks it for the experts alone |
| Parts apart | Where does the time go? |
| Without barriers | How long do cores stand idle at the end of the heavy dispatches? The outputs are wrong, so it is a diagnostic for [issue #116](https://github.com/ddonofrio/lwie/issues/116) and no candidate. Isolated waits cost 6 to 16 µs after an expert dispatch at 1 to 8 rows and about 1 µs after a small one |
| Without the expert passes, and those passes alone | Do the passes take longer inside a step than their 2.4 ms alone, as Splash's seem to? |

Splash's times come from its own profile, with its own store and text. So this comparison of the two is a first bearing. [Issue #95](https://github.com/ddonofrio/lwie/issues/95) holds the one that counts.

## Evidence

- Code: [the engine](../../modules/apple-m5-pro/qwen4/compute/src/engine/device.rs) and [the program that scores, generates and times](../../modules/apple-m5-pro/qwen4/compute/examples/plain_step/main.rs)
- Tests: [the step on a small made model](../../modules/apple-m5-pro/qwen4/compute/tests/engine.rs)
- Guide: [the plain step](../../modules/apple-m5-pro/qwen4/plain-step.md)
- Emulation on Linux, not a device: the small model agrees with the reference with and without missing experts, in every form that needs no waiting kernel
- Report: [the first plain step](../../benchmarks/results/qwen4-plain-step/README.md), with its tables
- Raw output on the Mac mini: `~/lwie-plain-step-results`
- **Missing.** A run beside Splash, which belongs to issue #95, and the cause of the slow step with the host.

## History

- 2026-12-24 · Opened with the engine, its test and the program. The code type-checks for Apple silicon. No device has run it.
- 2026-12-24 · The test ran in the Linux emulation and first failed. Two of 14 tokens had one expert swapped at router scores 0.0017 and 0.0006 apart. The test now allows such a near-tie and still fails for a text with another token. It also showed that a chained pass gave other bits than the two passes of a block with misses. Issue #84 has since made both round alike, and the test asks for equal bits again.

- 2026-12-24 · Confirmed on the M5 Pro. Both counts pass: 95.83% of the first choices and 96.21% of the odds. The device takes 12.5 ms, below the 13.73 ms of the falsifier and at the slow end of the prediction. The early start won by 0.25 to 0.35 ms in every round, slightly more than the 0.3 ms predicted as its limit, and became the default. Four waiting rows beat 0 and 16. All waits take 2.4 ms, so the competing explanation holds in part: the step still waits for a fifth of its time.

## Next step

[Issue #116](https://github.com/ddonofrio/lwie/issues/116) works on the 2.4 ms of waits. Reopen this question if a kernel of the step changes its rounding, or if the comparison of issue #95 contradicts these times.

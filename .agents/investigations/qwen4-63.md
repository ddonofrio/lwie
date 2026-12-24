# QWEN4-63 · What does Qwen4 lose when its 8-bit matrices are read with fewer bits?

**Status.** Open · **Stage.** Offline experiment · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, scalar reference on the CPU, 4,096 positions · **Opened.** 2026-12-24

## Reason

[Issue #142](https://github.com/ddonofrio/lwie/issues/142). A pass is bound by its bytes, and 875 MB of the 2.61 GB of a one-row pass are Q8_0 matrices of the blocks. Fewer bits cost fidelity, so the maintainer decides. This entry only measures, and the engine does not change.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The unchanged reference with int8 keys and values agrees with Splash's `run-4` at 95.63% of the first choices and 96.18% of the odds ([QWEN4-14](qwen4-14.md)). The marks are 94.51% and 95.07% |
| Mechanism | Fewer bits add an error to every product. Six bits add less than the rounding that the model already bears, such as bf16 rows. Competing explanation: the mixes and the outputs write into the streams that every later block reads, so their errors add up over 40 blocks |
| Prediction | Six bits in every family lose less than 0.3 points of both figures. Four bits by dropping lose more, and fitted scales lose less than dropping at the same bits. The shared expert and the attention lose least, the mixes most for their bytes |
| Limit of the gain | Bytes only: 218 MB less with 6 bits is 0.7 ms of a pass at 307 GB/s, and 435 MB less with 4 bits is 1.4 ms. Nothing is timed |
| Control | The unchanged int8 reference in the same run. A second control, floating keys and values, shows how far a harmless change moves each figure |
| Inputs | The four texts of [the fidelity protocol](../../benchmarks/qwen4-fidelity.md), 2,048 positions of code and 2,048 of prose, against `run-4`. `run-1` is reported beside it |
| Invariants | The gates of the experts, the routed experts, the second half of the mixes, the recurrent inputs and the head stay as the file has them. The output mix is not a matrix of a block and stays too |
| Falsifier | Six bits in every family lose more than 0.3 points of either figure, by dropping and by fitting |
| Measurement | [The run](../../benchmarks/results/qwen4-weight-bits/run.py) of [the reference's option](../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md#fewer-bits) |
| Decision | If the falsifier holds, close. Otherwise measure four and five bits and each family, and give the table to the maintainer |

**How to read a loss.** A first choice differs or not, so 0.3 points are 12 positions of 4,096. Where two arms change about 120 positions between them, chance alone moves the figure by about 0.27 points. The run therefore also gives three finer figures: each loss with its standard error over the positions, the distance from the control itself, and the *surprise*, minus the logarithm of the odds given to the token that the text holds next. The ticket's rule stays as written, and these figures say how much of a loss is chance.

**Arms.** `drop` keeps the first bits of each code, rounded to the nearest, with the file's scales. `fit` makes new scales and minimums as llama.cpp does for Q4_K and Q5_K. The 5-bit arm is not in the ticket. It is there because Q5_K has a fast kernel already and saves 35% of the bytes.

| Order | Arm | Question |
| ---: | --- | --- |
| 1 | Control | |
| 2 | Floating keys and values | How far does a harmless change move the figures? |
| 3, 4 | Every family, `drop6` and `fit6` | The stop rule |
| 5 to 7 | Every family, `drop4`, `fit4` and `fit5` | How much do four and five bits lose? |
| 8 to 15 | Outputs, mixes, attention and shared expert alone, with the better way of 6 and of 4 bits | Which families does the model not feel? |

## Evidence

- Code: [the matrices with fewer bits](../../modules/apple-m5-pro/qwen4/compute/src/reference/coarse.rs), with their tests
- Both fits were compared with llama.cpp's C code at `7b923e60`, on 1,048,576 made weights: every decoded value has the same bits

## History

- 2026-12-24 · Opened before the first run.

## Next step

Run the first four arms on the Mac mini.

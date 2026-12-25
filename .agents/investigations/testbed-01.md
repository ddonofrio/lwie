# TESTBED-01 · Hold the Mac at one speed while engines are timed

**Status.** Open · **Stage.** Device test · **Scope.** Mac mini with M5 Pro, 24 GiB, LWIE and Splash with Qwen4-35B-A3B · **Opened.** 2026-12-25

## Reason

The same binary gave different times on the same Mac. With Qwen4 at 32,000 tokens, LWIE took 12.6 s to the first token after a rest and 15.0 s right after a Splash process, with the GPU at a lower clock. The maintainer asked for a testbed that can be relied on before any further timing.

## Explanation

**Mechanism.** The GPU slows down at about 101 °C. The automatic fan starts at 1,000 rpm and needs about two minutes to reach 4,900 rpm, so the GPU gets to that temperature first. A process then inherits the heat and the fan speed that the process before it left.

**Prediction.** With the fan at its maximum the GPU stays under that temperature and at its highest clock, 1,620 MHz, and equal prompts take equal times whatever ran before. Low clocks with the fan at its maximum, or a spread as large as before, refute it.

## Evidence

- Tool: [steady.py](../../benchmarks/tools/steady.py), [steady.c](../../benchmarks/tools/steady.c), [tests](../../benchmarks/tests/test_steady.py)
- Rule: [guide](../../benchmarks/steady.md)
- Development note: [steady testbed](../notes/2026-12-25-steady-testbed.md)
- Tree of the engine: `57facddb`, a joined tree of open pull requests. The figures describe the Mac and belong to no release.

One LWIE process, prompts of 32,000 tokens, first token:

| Condition | Prompts | Time, s | Range | Lowest clock, MHz |
| --- | ---: | ---: | ---: | ---: |
| Automatic fan, back to back | 10 | 12.328 to 13.436 | 8.6% | 1,441 |
| Fan at maximum, back to back | 14 | 12.244 to 12.296 | 0.4% | 1,614 |
| Fan at maximum, rests of 0 to 120 s, all prompts | 32 | 12.244 to 12.320 | 0.6% | 1,614 |
| Automatic energy mode, automatic fan | 5 | 12.395 to 13.241 | 6.6% | 1,472 |
| Low Power, automatic fan | 6 | 23.3 to 23.9 | 2.2% | 780 |

Whole processes of both engines in mixed order, fan at maximum. Session 1 ran `S L L S S L L S L S`. Each process read 4,000, 32,000, 32,000, 100,000 and 32,000 tokens, with texts that the SSD cache already held. First token, mean and range in seconds:

| Visit of its process | LWIE, session 1 | Splash, session 1 |
| --- | ---: | ---: |
| 32,000 tokens, first | 12.334 (0.8%) | 12.209 (7.3%) |
| 32,000 tokens, second | 12.411 (0.6%) | 11.610 (1.2%) |
| 100,000 tokens | 40.843 (0.6%) | 37.349 (1.0%) |
| 32,000 tokens, after the 100,000 | 12.393 (0.8%) | 11.958 (1.3%) |

Five processes of each engine. The clock stayed at 1,617 MHz or more in all 50 visits.

- **Missing.** Verdicts of short prompts and of replies alone, for both engines. Other Mac models, and the cause of the slower first long visit of a process.

## History

- 2026-12-25 · Opened after the runs that showed the clock following what ran before.
- 2026-12-25 · Heat found as the cause. `pmset -g therm` and the thermal pressure reported a normal state while the GPU slowed down, so neither can validate a run.
- 2026-12-25 · The fan at its maximum held the clock in one process and in ten processes of both engines.

## Next step

Repeat the whole processes in another session and order. The entry closes as Confirmed when the means of every visit but the first long one agree within the ranges above.

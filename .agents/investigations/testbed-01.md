# TESTBED-01 · Hold the Mac at one speed while engines are timed

**Status.** Confirmed · **Stage.** Device test · **Scope.** Mac mini with M5 Pro, 24 GiB, LWIE and Splash with Qwen4-35B-A3B · **Opened.** 2026-12-25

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

| Visit of its process | LWIE, session 1 | LWIE, session 2 | Splash, session 1 | Splash, session 2 |
| --- | ---: | ---: | ---: | ---: |
| 32,000 tokens, first | 12.334 (0.8%) | 12.360 (0.3%) | 12.209 (7.3%) | 12.031 (1.4%) |
| 32,000 tokens, second | 12.411 (0.6%) | 12.452 (0.3%) | 11.610 (1.2%) | 11.620 (0.8%) |
| 100,000 tokens | 40.843 (0.6%) | 40.946 (0.2%) | 37.349 (1.0%) | 37.390 (0.3%) |
| 32,000 tokens, after the 100,000 | 12.393 (0.8%) | 12.426 (0.2%) | 11.958 (1.3%) | 11.924 (0.3%) |

Session 1 has five processes of each engine, session 2 has four, in the order `L S S L L S S L`. The clock stayed at 1,614 MHz or more in every prompt that shows it. Between the sessions the means differ by 0.33% at most, and by 1.5% in the first long visit of Splash.

Short prompts and replies alone, two processes of each engine, `L S S L`. The first two rows are the verdicts of the tool as of `c1736065`, which refused more than 5% of the time under 1,588 MHz:

| Interval | Engine | Accepted | Time that shows the clock | Highest GPU temperature |
| --- | --- | ---: | ---: | ---: |
| Prompt of about 400 tokens | both | 48 of 48 | none | 65 °C |
| Reply of 768 tokens | LWIE | 6 of 6 | 90% | 72 °C |
| Reply of 768 tokens | Splash | 3 of 6 | 93% | 65 °C |

The three refused replies held short dips to 1,487 to 1,581 MHz at 62 to 64 °C, with a mean of 1,608 to 1,617 MHz. Heat does not explain them. The rule became a limit on the mean clock, 99% of the highest, which bounds what the clock can cost. It accepts all six, and it refuses the prompts of the automatic fan with a mean of 1,598 MHz or less. The reason for the dips is unknown.

With the automatic fan the GPU stood at 99 to 101 °C in the seven slowest of ten prompts, and at 97.8 °C in one slow one, so the temperature alone does not separate slow runs. With the fan at its maximum it stayed at 97.8 °C or less.

The final limits, applied to the saved verdicts of these three sessions, accept 301 of 308 intervals and every one that the tables compare. The lowest mean clock is 1,607.9 MHz, in a reply of Splash. The seven refused are replies of 16 tokens in the warm-up visit, which fall between two temperature samples. The final tool takes the next sample there. 168 of the 308 show the clock, and the other 133 accepted rest on temperature and fan alone. The slow first long visit of Splash, 12.843 s, is accepted too: a verdict covers the state of the Mac and leaves the engine's own variation to the repeats.

A load that defeats the fan, from the dense product timer (`dense_time MODEL beside splash.metallib 20` at `e35dcb45`), fan at 4,892 rpm or more:

| Work | Busy GPU | Highest temperature | Mean clock | Verdict |
| --- | ---: | ---: | ---: | --- |
| Dense products, process 1 | 49.0 s | 101 °C | 1,556 MHz | Refused |
| Dense products, process 2 | 47.9 s | 101.1 °C | 1,605 MHz | Refused |
| Dense products, half as long | about 24 s | 98 °C | | Accepted |
| Prompts of 4,000 tokens, repeated, three runs | | 92 to 94 °C | 1,620 MHz | Accepted |

Qwen4 beside Splash, 628 visits of 26 and 27 December, fan at its maximum: 8 of Splash's were refused at 1,509 to 1,601 MHz, 7 of them replies of 1.9 to 3.5 s that repeat their request, with the GPU at 54 °C or less. In each of those 7 the only slow sample is the first busy half second after the pause between two visits, at 1,398 to 1,563 MHz. Every later one ran at 1,620 MHz. The clock rises there from the rate of a pause, and a short reply has too few other samples to outweigh it. The rule now leaves that sample out, for every engine. The eighth is a reply of 7.3 s at 1,601 MHz, accepted once that sample is out. The rule accepts all 8 and changes no other verdict of the 628. The pause itself stays in the engine's time.

`xcrun xctrace record --show-recording-options` in Xcode 27.3 offers no GPU performance state, in 8 templates and 9 instruments. The Instruments window was not checked.

- **Missing.** The cause of the short dips in a cool GPU. Other Mac models, and the cause of the slower first long visit of a process.

## History

- 2026-12-25 · Opened after the runs that showed the clock following what ran before.
- 2026-12-25 · Heat found as the cause. `pmset -g therm` and the thermal pressure reported a normal state while the GPU slowed down, so neither can validate a run.
- 2026-12-25 · The fan at its maximum held the clock in one process and in ten processes of both engines.
- 2026-12-25 · Confirmed: a second session in another order gives the same means within 0.33%. Short prompts and replies checked, and the clock limit moved from a share of slow samples to the mean.
- 2026-12-25 · Limit found: dense products without a pause for 48 s reach 101 °C with the fan at its maximum. The tool refuses those runs.
- 2026-12-26 · First long use: the Qwen3.5 battery, 166 processes in 8 h 36 min, none refused, 97.5 °C at most.
- 2026-12-26 · Saved verdicts of the three sessions judged again with the final limits.
- 2026-12-27 · The first busy sample after a pause left out: the clock still rises there, which had refused short replies in a cool GPU.

## Next step

Compare LWIE and Splash with the automatic fan, the state of a user's Mac. Reopen the entry when an accepted run falls outside the ranges above.

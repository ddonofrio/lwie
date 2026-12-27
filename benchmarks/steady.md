# Time engines on a Mac that keeps its speed

**Take every time and every rate on a Mac this way.** A figure counts only with the accepted verdict of its own run. The rule covers requests, kernels, comparisons with other engines and forms switched on by default. Counts, token agreement and memory need no clock and stay outside it.

## Why

The GPU slows down when it reaches about 101 °C. macOS leaves the fan near its minimum when the work starts and takes about two minutes to raise it, so the GPU gets there first. `pmset -g therm` and the thermal pressure of `powermetrics` report a normal state all along. The speed of a run then depends on what ran before it.

[TESTBED-01](../.agents/investigations/testbed-01.md) measured it on a Mac mini with M5 Pro (`Mac17,16`, 24 GiB, macOS 27.2.1, High Power). One LWIE process read uncached Qwen4 prompts of 32,000 tokens, back to back:

| Fan | Prompts | First token, s | Range | GPU clock, MHz |
| --- | ---: | ---: | ---: | ---: |
| Automatic | 10 | 12.33 to 13.44 | 8.6% | 1,441 to 1,611 |
| At its maximum, 4,900 rpm | 14 | 12.24 to 12.30 | 0.4% | 1,614 to 1,620 |

The highest clock is 1,620 MHz. Rest helps only the first prompt after it. The Automatic energy mode slows down in the same way, and Low Power runs at about half the clock.

## What the tool does

[steady.py](tools/steady.py) with [steady.c](tools/steady.c):

1. holds the fan at its factory maximum from the start of a session to its end, and gives it back to macOS afterwards, also when the program that holds it dies.
2. waits before each process until the hottest GPU sensor is at 65 °C or less and the fan at full speed. It refuses to start on battery, outside High Power (`powermode 2`), beside another engine or beside other heavy work.
3. records the state of the Mac before each process and what ran before it (`LABEL.before.json`), and the GPU clock, power and temperature, the fan and the whole system's power during it (`LABEL.samples.jsonl`).
4. judges the timed intervals (`LABEL.verdict.json`). It refuses an interval whose mean GPU clock is under 99% of the highest, whose GPU passed 99 °C, whose fan slowed down, or whose samples have a hole of over 3 s or show no temperature. The clock is read only from half seconds in which the GPU never paused. The first of them after a pause is left out, because the clock is still rising there, and `rising_s` gives the seconds left out. Work that never keeps the GPU busy for two half seconds in a row therefore shows no clock. `clock_share` says how much of the interval they cover: most of a long prompt or a long reply, and nothing of a prompt under a second. There the temperature and the fan decide alone, and a report says that the clock was not shown.

It needs `sudo` without a password for the fan and `powermetrics`, and the Xcode command line tools. From the repository root:

```sh
export PYTHONPATH=benchmarks
python3 -m tools.steady run OUT LABEL -- COMMAND ARGUMENT...   # exit 3: refused
python3 -m tools.steady judge OUT/LABEL.samples.jsonl [START_NS END_NS ...]
python3 -m tools.steady release                                # the fan back to automatic
```

A program that times several processes holds one testbed around all of them. Give the verdict the timed intervals alone, in nanoseconds of `CLOCK_MONOTONIC`, because loading a model leaves the GPU idle:

```python
with steady.Testbed(OUT) as bed:
    bed.before("lwie-1")
    with bed.during("lwie-1") as run:
        intervals = time_one_process()
    verdict = run.verdict(intervals)
```

Set High Power once in System Settings, Energy. The tool reads that setting and leaves it alone.

## The rule for a measurement

1. Hold the testbed for the whole session. Keep the records of every run with its results, the refused ones included. Repeat a refused run, leave its times out of every figure, and report the refused runs of each engine beside the counted ones.
2. Compare only runs of one session, with the order mirrored, such as `ABBA BAAB`, so that each arm follows each other arm equally often. Take at least four processes of each arm.
3. Compare a visit only with visits at the same place in its process. The first long visit of a process differs at full clock: at 32,000 tokens it took 4% to 10% longer than the next in Splash, and changed by up to 2% in LWIE. Leave it out, or report it apart.
4. Report the range of equal runs beside each difference. A difference inside that range is unresolved.
5. Take a rate of generation from many replies. At constant clock the rate of one reply with speculation on went from 82 to 159 tokens/s in Splash and from 163 to 215 in LWIE, so the clock alone leaves it open.
6. State whether the texts were new or had been read before, because Qwen4 reads missing experts from the SSD.
7. Name the condition wherever a figure is published: fan at its maximum, High Power.

With this rule the first token of 18 processes of LWIE and Splash, at 32,000 and 100,000 tokens, varied by 1.3% at most inside a session, and its mean by 0.33% at most between two sessions with another order. Both leave out the first long visit of each process. The [journal entry](../.agents/investigations/testbed-01.md#evidence) has the tables.

The repeated Qwen3.5 battery then ran 166 processes of LWIE and llama.cpp in 8 h 36 min, with prompts of 10,000 to 110,000 tokens. No run was refused, the GPU stayed at 97.5 °C or less, and two mirrored rounds differ by 1.5% at most.

## Before you publish the records

`LABEL.before.json` names the busiest programs of the Mac and the command lines of engines. Remove `busiest`, `disturbing` and `engines` before you publish it.

## Limits

The evidence is prompts of 4,000 to 100,000 tokens, and long replies. Intervals under a second show no clock. A sample takes half a second, so repeat short work back to back until it fills some seconds when its clock matters.

The fan at its maximum does not cool every load. Large matrix products back to back, with almost no pause for 48 s, reached 101 °C and a mean clock of 1,556 and 1,605 MHz, and the tool refused both runs. The same products for about 24 s stayed at 98 °C and passed. Keep each process of a kernel timer under 24 s of busy GPU until a measurement covers the range between.

Three replies of Splash held short dips of the clock at 62 to 64 °C. Heat does not explain them and the cause is unknown. They cost under 1% of the clock, so the rule accepts them and `slow_share` shows them.

The settings and thresholds were checked on one Mac mini with M5 Pro. The fan is set through the undocumented keys `F0md` and `F0Tg` of the system controller, and `steady.c` reads the maximum from the machine. Check another model with a sustained run before trusting a verdict there. A Mac without a fan needs another method.

The fan at its maximum is louder and is a condition of the measurement. With the automatic fan, sustained prompts took up to 8.6% longer. Speeds of both engines under that condition need their own comparison.

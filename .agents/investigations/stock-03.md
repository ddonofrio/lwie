# STOCK-03 · Compare LWIE with stock llama.cpp from one starting condition

**Status.** Confirmed · **Stage.** Device test · **Scope.** OmniCoder-9B Q8_0 on Apple M5 Pro through the public SDK · **Opened.** 2026-12-25

## Reason

The GPU clock of the test Mac falls under sustained work and recovers with rest. [STOCK-01](stock-01.md) and [STOCK-02](stock-02.md) left this uncontrolled, and STOCK-02 compared values of different days. The maintainer asked in issue [#210](https://github.com/ddonofrio/lwie/issues/210) for the whole set again.

## Explanation

The study runs the current LWIE and stock llama.cpp side by side at every point of STOCK-01, in two rounds, and starts every process under one measuring rule. It also measures the ordinary SDK load.

The prediction is a shorter request for LWIE at every point, except several simultaneous requests with MTP on, where the first driver of LWIE verified one request at a time and stock verified them together. A difference within the distance between the two rounds leaves a point unresolved.

## Evidence

- [Method](../../benchmarks/results/omnicoder-m5-pro-v4/method.md) and [commands](../../benchmarks/results/omnicoder-m5-pro-v4/reproduce.md)
- Development note: [preparation](../notes/2026-12-25-third-benchmark-study.md)
- [Report](../../benchmarks/results/omnicoder-m5-pro-v4/report.md) and [evidence](../../benchmarks/results/omnicoder-m5-pro-v4/data/evidence/release.json)

## History

- 2026-12-25 · Opened with the schedule, analysis and report generator tested on synthetic values. The [steady testbed](../../benchmarks/tools/steady.py) is the measuring rule.
- 2026-12-26 · Both rounds completed at `a79cfe8e`: 166 processes, none refused, with the clock at its maximum. The rounds differ by at most 1.5% in request time.
- 2026-12-26 · **The prediction holds.** With one coding request LWIE takes less time at every prompt length: 9% to 34% less with MTP off, where generation is 4% to 12% faster, and 19% to 39% less with MTP on, where it is 11% to 29% faster. The prompt gives the rest. The ordinary load takes 33% to 46% less than llama.cpp with MTP at a depth of four, the only depth measured. With MTP on and requests served in turns, two of 10K take 3% less, four are level and eight take 23% more. Aggregate generation is also slower than stock with MTP off at eight requests (-15%). The 10K conversation diverges from stock at token 770 with MTP on, as in the earlier studies.
- 2026-12-26 · The turns came from the benchmark driver, so the points with several requests and MTP ran again through the engine's own joint pass, every token equal to the reference. Two rounds ran, each with a llama.cpp process that repeats the earlier value within 0.7%. LWIE takes 20% less time at two requests of 10K, 18% at four and 37% at two of 50K, and is level at eight (1.5%). Its aggregate generation does not grow with the requests: 122, 121, 125 and 127 tokens/s at one, two, four and eight, while stock goes from 78 to 199, so four requests are level (2%). Generation at eight requests is 36% slower than stock, because the pass of eight rows leaves no room for drafts. The rounds lie up to 2.9% apart, more than in the main schedule, and the cause of that distance is not proven. The report left out memory efficiency, whose resident size omits most of the GPU memory of LWIE.
- 2026-12-26 · The wired memory of the whole Mac, the same measure for both engines, puts LWIE above stock with one request of 10K or 50K: 0.7 to 0.9 GiB at the peak of the first request, 0.4 to 0.7 GiB in the memory held throughout it. Two rounds in opposite orders agree, and every token equals the reference. Peaks of LWIE rise up to 0.3 GiB above its held memory in some visits, for a cause not studied. Stock's own log explains the 12.54 GiB that stock holds without MTP: weights, context and work space, with the token table of 1.01 GiB left to the CPU as a mapped file, which this measure leaves out. LWIE loads that table into GPU memory because its kernels read it there. The table exceeds the whole held difference of 0.68 GiB in that case. [Issue #226](https://github.com/ddonofrio/lwie/issues/226) takes it out.

- 2026-12-27 · LWIE 0.49.0-alpha at `006c8ea0`, with the changes of [SPEC-03](spec-03.md), ran eight requests of 10K again: two processes for each MTP setting, all accepted, every token equal to the reference. With MTP off it takes 108.0 s against 128.1 and generates 159.1 tokens/s against 154.5, a difference as small as the distance between rounds, so level. With MTP on it takes 91.2 s against 123.0 and generates 236.4 tokens/s against 199.2. One llama.cpp process for each setting repeats its published value within 0.2%.
- 2026-12-28 · The same build of 0.49.0-alpha ran one, two and four requests again, so one build gives the whole scaling line. Fourteen processes, all accepted, every token equal to the reference. The values repeat those of 0.41.0-alpha within about 1%, and LWIE keeps its lead in request time.

## Next step

The generation of prose with MTP on is still slower than stock. The service would need to use the joint pass before an application sees any of these rates with several requests.

# How the fifth study is measured

[Return to the index](README.md) · [Commands](reproduce.md)

The study keeps the prompts, the stock replies, the clocks, the pinned llama.cpp, the memory readings and the rule for accepting a process of the [fourth study](../omnicoder-m5-pro-v5/method.md). This page states what differs, and repeats the condition that both engines share.

## The same condition for both engines

**[steady.py](../../steady.md) holds the fan at its maximum for LWIE and for llama.cpp alike, and waits for the same cool GPU before each process of either.** It records clock, temperature and fan. A process whose timed request broke the rule is refused, listed in the report and run again under the same limit. Every request runs at temperature 0 and takes 1,024 output tokens.

**A process starts only when its model and its work space fit in the memory that macOS reports as free.** That count leaves out files that macOS keeps as active cache. So when a process of either engine has waited a minute, [series.py](protocol/series.py) drops the file cache with `purge`. This comes before the wait for a cool GPU, and the engine loads its model again before the timed request. It happened before six processes, all of the third round of llama.cpp: 40K, 60K, 90K, 50K × 2 and 10K × 8 with MTP, and 110K without it. No process of LWIE needed it. The two stored rounds ran without this step.

## Rounds

| Engine | Rounds at each point | When |
| --- | ---: | --- |
| LWIE, final version | 2 | 31 December 2026, the second in the opposite order of arms |
| llama.cpp | 3 | The two of the fourth study, 30 December 2026, and one of this session |

llama.cpp, the prompts, the Mac and the testbed are the same in the three rounds, so its stored rounds count. The third says whether the Mac still gives the same values, and its distance from the others is in the table of repeatability. In this session all the processes of llama.cpp ran first, and those of LWIE after them.

## Arms

| Arm | Build and settings |
| --- | --- |
| llama.cpp, MTP off and on | Stock `7b923e60`, the published binaries and options, checked by hash. Four drafts with MTP |
| LWIE, MTP off | LWIE without a prediction head |
| LWIE, adaptive MTP | LWIE as an application loads it, with the prediction head beside the model. It chooses the number of drafts |

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. The fourth study also held LWIE to four drafts for one request. This one measures LWIE as it is served.

## Several requests at once

With several requests at once LWIE runs through the [benchmark driver](../omnicoder-m5-pro-v5/method.md#several-requests-at-once) of the fourth study. The LWIE service answers one request at a time.

## Requests of a process

Each process loads the model and its first request is the timed one, for both engines. The [comparison with oMLX](../omnicoder-omlx-m5-pro/method.md) times the request after a short one, because oMLX loads its model with the first request. So LWIE's values of the two reports differ, and each belongs beside the engine of its own report.

At 10K and 110K tokens the arms with a fixed setting also answer a second request without a pause.

## Replies

Every reply is compared token by token with the stock reply of the first study, or with the first round of llama.cpp where there is none. LWIE's default forms round some sums in another order, so a reply can part where two tokens are equally likely.

Each reply that parts is judged at the first different token. llama.cpp calculates that position again from the shared text, as one sequence alone, with [judge.py](protocol/judge.py) and [teacher.cpp](protocol/teacher.cpp). The two tokens must be its two first choices, and their logits must differ by at most 0.25. The report lists every place with its verdict, and gives the logits of a place that does not pass.

## Reading the values

Each point is the median of its rounds, and its line joins the lowest and the highest. With two rounds the median is their midpoint. A comparison is level when the ranges of the two engines meet.

The [rule of this Mac](../../steady.md) asks for four processes of each arm, in one session and in mirrored order. This study keeps two of LWIE and three of llama.cpp for each point, and two of those three are of the day before. It covers many points instead. The third round of llama.cpp is within 0.43% of the midpoint of its first two in every speed value.

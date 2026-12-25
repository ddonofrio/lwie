# How the third study is measured

[Return to the index](README.md) · [Commands](reproduce.md) · [Method of the first study](../omnicoder-m5-pro-v2/method.md)

The study keeps the inputs, capacities, output budget, clocks, reference outputs and visits of the first study. This page states what differs. Every value in its report comes from its own rounds.

## Arms

| Arm | Build and settings |
| --- | --- |
| llama.cpp, MTP off and on | Stock `7b923e60`, the published binaries and options, checked by hash |
| LWIE, MTP off and on | The current version, with a fixed depth of four when MTP is on |
| LWIE, ordinary load | The default SDK load with the prediction head beside the model |

The first two rows use the same settings, so their differences come from the engines. The last row shows what an application gets without choosing options. It covers the 10K to 110K coding prompts.

LWIE finds a prediction head beside the model and behind links. Its MTP-off and fixed-depth arms therefore read an APFS clone of the model in a folder without one. Prefix reuse stays off in every arm, so the second request processes its whole prompt. The pilot requires zero reused positions.

With several requests, the parallel driver of LWIE runs one joint pass with MTP off. With MTP on it verifies one request per pass, in turns, while llama.cpp puts all requests in one batch.

## Starting condition

The GPU clock of this Mac falls under sustained work and recovers with rest. A process that starts after a long one is therefore slower, whichever engine it runs. Earlier studies left this uncontrolled.

This study applies one measuring rule to every process of both engines. The rule prepares the machine before the process, records it while the process runs, and accepts or refuses the process afterwards. A refused process is excluded for the reason `conditions`, and its whole case repeats with all its arms. The [rule](protocol/conditions.py) is not installed yet, and the long run refuses to start without it.

Each process serves two requests. The first one starts from the prepared condition and gives the main values. The second one follows without a pause, so its speed is reported apart.

## Schedule

One round launches 83 processes. Each process loads the model once and serves both requests. All arms of a case run one after another. The arm that starts rotates from case to case, and round 2 runs each case in the reverse order of round 1.

A process that breaks a host rule or the measuring rule repeats its whole case, up to twice. The report uses the first two complete rounds of each case. An output that differs from the stock reference completes its round, stays out of the performance values and is listed.

The ledgers of the earlier studies predict 4.2 hours of requests per round. Two rounds take about 12 hours with 60 seconds of rest before each process, and about 17 hours with 180 seconds. These are estimates.

## Reading the values

Each point is the midpoint of two rounds, and its whiskers join both observations. Two rounds describe a value and its repetition. They supply no confidence interval. The report gives the distance between the rounds of every metric. Read a difference between the engines that is smaller than that distance as unresolved.

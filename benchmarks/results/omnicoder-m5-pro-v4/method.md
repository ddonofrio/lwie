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

## Several requests at once

llama.cpp puts all requests in one batch. LWIE runs one joint pass too: with MTP off in the main schedule, and with MTP on in the [joint passes](protocol/joint.py), which ran after it on the same day. That program uses the [engine's own loop](parallel/install.py) and compares every token with the stock reference. The loop of 0.41.0-alpha holds eight rows per pass, shared by the last token and the drafts of every request, and chooses how many drafts each one gets from the head and from repeated text. With eight requests it has no room for drafts. llama.cpp proposes four per request.

Each round of the joint passes includes one llama.cpp process, which ties them to the main schedule. The main schedule also ran the LWIE arm with MTP in turns, one request per pass. Those values stay in the evidence and out of the report.

A [later program](protocol/again.py) measured one to eight requests of 10K again with LWIE 0.49.0-alpha, with MTP off and on. The passes of that version hold sixteen rows when eight requests run. One session ran eight requests and another one, two and four, with the same build. Two processes gave each point, in mirrored order, and one llama.cpp process for each MTP setting ties each session to the main schedule. The charts and tables name that version, and the report keeps the values that it replaced.

All of this happens in the benchmark driver. The LWIE service answers one request at a time.

## Drafts of the conversation

Two tokens nearly tie at output token 770 of the 10K conversation, and each engine takes another one. The acceptance chart therefore counts the verifications of both engines up to that token.

## Starting condition

The GPU of this Mac slows down when it reaches about 101 °C, and the automatic fan rises too late to prevent it. A process that starts after a long one is therefore slower, whichever engine it runs. Earlier studies left this uncontrolled.

This study applies one measuring rule to every process of both engines, with [steady.py](../../tools/steady.py). The rule holds the fan at its maximum for the whole series, in High Power mode. Before the process, it waits until the GPU is at 65 °C or less. During the process it records the GPU clock, its power and temperature, and the fan. Afterwards it judges the timed interval of each request: the mean clock must reach 99% of the highest one, the GPU must stay at 99 °C or less, and the fan must keep its speed. When either request breaks the rule, the process is excluded for the reason `conditions`, and its whole case repeats with all its arms. The run freezes the digest of the measuring tool, so the whole series uses one rule. The report gives the range of clock, temperature and fan for each engine.

Each process serves two requests. The first one follows the load of the model, so it can include work that an engine does once per process. It gives the main values, as in the earlier studies. The second one follows without a pause and is reported apart. Compare first with first and second with second.

## Memory

The resident size of a process omits most of the GPU memory of LWIE. The [memory program](protocol/memory.py) therefore reads the wired memory of the whole Mac before each process and twice a second while it generates, and reports the difference. Two rounds in opposite orders run one process per arm at 10K and 50K, with the capacity of the single requests. File cache that macOS can release, such as a mapped file, stays outside this measure. A change in the memory of another program would enter the value.

## Schedule

One round launches 83 processes. Each process loads the model once and serves both requests. All arms of a case run one after another. The arm that starts rotates from case to case, and round 2 runs each case in the reverse order of round 1.

A process that breaks a host rule or the measuring rule repeats its whole case, up to twice per round and in the order of the round that it replaces. The report uses the first complete run of each round. It also counts the excluded processes of each engine and shows their values beside the ones that count, because an engine that heats the GPU more could break the rule more often. An output that differs from the stock reference completes its round, stays out of the performance values and is listed.

The ledgers of the earlier studies predict 4.2 hours of requests per round. Two rounds take about 9 hours, and the wait for the starting condition adds to that. Each minute of wait per process adds 2.8 hours. These are estimates.

## Reading the values

Each point is the midpoint of two rounds, and its whiskers join both observations. Two rounds describe a value and its repetition. They supply no confidence interval. The report gives the distance between the rounds of every metric. The rule of this Mac asks for four processes of each arm in a comparison. This study keeps two per point, the number that the maintainer chose, and covers 11 prompt sizes and three widths instead. Read a difference between the engines that is smaller than that distance as unresolved.

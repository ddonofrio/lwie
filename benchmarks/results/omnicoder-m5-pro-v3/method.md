# How the second study is measured

[Return to the index](README.md) · [Commands](reproduce.md) · [Method of the v0.0.1 study](../omnicoder-m5-pro-v2/method.md)

The study keeps the inputs, capacities, output budget, clocks, reference outputs and visits of the v0.0.1 study. This page states what differs.

## Arms

| Arm | Build and settings | Source of its values |
| --- | --- | --- |
| llama.cpp, MTP off and on | Stock `7b923e60` | Published on 21 December 2026 |
| LWIE 0.0.1, MTP off and on | `a8eb13d0` | Published on 21 December 2026, with control points measured again |
| Current LWIE, MTP off and on | Fixed depth of four with MTP on | Measured |
| Current LWIE, ordinary load | The default SDK load with the prediction head beside the model | Measured |

The first three rows use the same settings, so their differences come from the engines. The last row shows what an application gets without choosing options. It covers the 10K to 110K coding prompts.

The current version finds a prediction head beside the model and behind links. The MTP-off and fixed-depth arms therefore read an APFS clone of the model in a folder without one. Prefix reuse stays off in every arm, so the reset visit processes its whole prompt. The single-request adapter reports the positions it reused, and the pilot requires zero. The parallel driver keeps no prefix copy.

Prompt blocks share weight expansions as the module selects: four blocks up to 90,000 tokens and eight from there. A process starts when the available memory covers the model, its lanes, the prediction head and that scratch, with 1 GiB to spare.

## Reused values and control points

The published llama.cpp values stay valid because the engine revision, the model, the prompts and the machine are the same. LWIE 0.0.1 runs again inside the new rounds at four points: 10K and 100K with one request, 50K with two, and 10K with eight. Each point runs with MTP off and on, and checks request time, prefill rate and generation rate on both visits.

A control point passes within 3% of its published value with MTP off and 5% with MTP on. The wider MTP limit is a planning choice for its larger spread. When a point fails, the report says so in its opening, and the README keeps its current values. The next step is then to find the cause or to measure the reused arms again.

## Schedule

One round launches 55 processes. Each process loads the model once and serves the first visit and the reset visit. Round 2 runs each case in the reverse order of round 1. A host rule can exclude a process for thermal, memory, power or clock reasons, as in the v0.0.1 study. The whole case then repeats with all its arms, up to twice. The report uses the first two complete rounds of each case. An output that differs from the stock reference completes its round, stays out of the performance values and is listed.

The v0.0.1 ledger predicts about 2.8 hours per round and 5.6 hours in total, with 13 seconds of loading and rest per process. This is an estimate for the speed of v0.0.1.

## Reading the values

Each new point is the midpoint of two rounds, and its whiskers join both observations. Two rounds describe a value and its repetition. They supply no confidence interval. The published values keep their eight rounds at 10K and 20K and one elsewhere. The reused and the new values come from different days, so read a difference smaller than the control limits as unresolved.

Process memory leaves out Metal allocations. The comparison between versions therefore reports the Metal allocation that the adapter records.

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

Prompt blocks share weight expansions as the module selects. Without prefix copies it takes four blocks below 90,000 tokens and eight from there, with or without the head. Every measured arm of the current version runs those counts.

A default load also keeps three prefix copies. With the head it then takes three blocks from 7,169 to 32,000 tokens and six from 90,000. The ordinary-load arm turns the copies off so that both visits process the whole prompt, so it runs with more shared blocks than a default load at those lengths. The difference is at most two weight expansions of about 75 ms each, 0.15 s in total. This is an estimate from the [prompt measurements](../../../.agents/investigations/splash-02.md). The time to take the copies is also outside this study.

A process starts when the available memory covers the model, its lanes, the prediction head and that scratch, with 1 GiB to spare.

## Reused values and control points

The published llama.cpp values are reused because the engine revision, the model, the prompts and the machine are the same. The control points check whether the machine still gives the same times. LWIE 0.0.1 runs again inside the new rounds at four points: 10K and 100K with one request, 50K with two, and 10K with eight. Each point runs with MTP off and on, and checks request time, prefill rate and generation rate on both visits.

A control point passes within 3% of its published value with MTP off and 5% with MTP on. The wider MTP limit is a planning choice for its larger spread. When a point fails, the report and the README state the size of the shift beside the values. This rule replaced the original one, which kept the README unchanged, after the results were known. The maintainer chose to publish the measured rounds.

## Repeated values

The control points of the measured rounds failed, so part of the difference in prompt and request time may come from the machine. The [schedule](protocol/study.py) holds a second set of experiments for this case. One round runs stock llama.cpp and v0.0.1 at every compared point, with and without MTP, in 80 processes. The current version runs at the same four control points, under the same limits. These points check the conditions of the repeated round against its own measured rounds. Consecutive cases run their arms in opposite orders. This round has not run.

## Schedule

One round launches 55 processes. Each process loads the model once and serves the first visit and the reset visit. Round 2 runs each case in the reverse order of round 1. A host rule can exclude a process for thermal, memory, power or clock reasons, as in the v0.0.1 study. The whole case then repeats with all its arms, up to twice. The report uses the first two complete rounds of each case. An output that differs from the stock reference completes its round, stays out of the performance values and is listed.

The v0.0.1 ledger predicts about 2.8 hours per round and 5.6 hours in total, with 13 seconds of loading and rest per process. This is an estimate for the speed of v0.0.1.

## Reading the values

Each new point is the midpoint of two rounds, and its whiskers join both observations. Two rounds describe a value and its repetition. They supply no confidence interval. The published values keep their eight rounds at 10K and 20K and one elsewhere. The reused and the new values come from different days, so read a difference smaller than the control limits as unresolved.

The published llama.cpp memory depends on the process that ran before. The peak resident memory at 10K and 20K is 0.09 to 0.15 GB higher when the previous process was the same llama.cpp mode, because more of its model file stays in the file cache. The v0.0.1 ledgers record the order. All measured llama.cpp processes ran after an LWIE process or after the other llama.cpp mode, except one of eight rounds in each mode at 10K and 20K. The first processes of the 30K to 110K schedule and of the 50K pair study have no recorded predecessor. The 30K one shows the lower peak, and the state of the 50K one is unknown. The medians and the other single observations therefore describe the state with the lower peak.

Process memory leaves out Metal allocations. The comparison between versions therefore reports the Metal allocation that the adapter records.

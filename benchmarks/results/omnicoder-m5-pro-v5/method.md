# How the fourth study is measured

[Return to the index](README.md) · [Commands](reproduce.md)

The study keeps the coding prompts, the stock replies, the output budget of 1,024 tokens, the clocks and the pinned llama.cpp of the [first study](../omnicoder-m5-pro-v2/method.md). This page states the rest.

## Arms

| Arm | Build and settings |
| --- | --- |
| llama.cpp, MTP off and on | Stock `7b923e60`, the published binaries and options, checked by hash. Four drafts with MTP |
| LWIE, MTP off and on | The beta. One request with MTP is held to four drafts, like llama.cpp |
| LWIE, adaptive MTP | The beta as an application loads it, with the prediction head beside the model. It chooses the number of drafts |

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass.

LWIE finds a prediction head beside the model. The arms without one read an APFS clone of the model in another folder. Prefix reuse is off in every arm, so each request processes its whole prompt.

## Cases

| Cases | Capacity of each request | Arms |
| --- | ---: | --- |
| Coding prompts of 10K to 110K tokens, in steps of 10K | 131,072 | All five |
| Prose and conversation of 10K | 131,072 | The three with MTP |
| A coding prompt of 125K | 131,072 | All five |
| One and two requests of 50K, code | 51,200 | The first four |
| One, two, four and eight requests of 10K, code | 12,288 | The first four |
| Two, four and eight requests of 10K, prose | 12,288 | The two with MTP |

The 125K prompt is the 110K one with the first files of its corpus again before the task. Each request of prose reads the same diary, turned by 1,100 tokens from the one before.

## Several requests at once

Both engines put every live request in one pass. LWIE runs its own joint loop through a [benchmark driver](parallel/install.py), which lets the client read the tokens of each pass when it ends. With MTP that loop chooses how many drafts each request gets, from the head and from repeated text, so the charts and tables name it adaptive MTP. The LWIE service answers one request at a time.

## Starting condition

[steady.py](../../steady.md) holds the fan at its maximum for both engines, waits for the same cool GPU before each process and records clock, temperature and fan. So heat does not slow either engine. A process whose timed request broke the rule is refused, listed in the report and run again.

## Requests of a process

Each process loads the model and answers one request, or one group of requests. At 10K and 110K tokens the four arms with a fixed setting also answer a second request without a pause. The other points have no second request.

## Memory

macOS wires the memory that a GPU uses, whichever program allocated it. The program reads the wired memory of the whole Mac before each process and every 0.2 s during it, and reports the difference. The peak of the prompt covers the arrival of the requests to the last first token, and the values of the reply the rest. File cache that macOS can release, such as a mapped file, stays outside this measure.

## Replies

Every reply is compared token by token with the stock reply of the first study. In code a difference stops the series. The 125K prompt and all requests of prose but the first have no stored reply, so the two engines are compared with each other. Every reply holds 1,024 tokens, so a reply with other tokens keeps its time, and the report lists where it parts. The acceptance of drafts counts the tokens that both engines share.

## Reading the values

Each point is the midpoint of two rounds, and its line joins both. The arm that starts rotates from case to case, and the second round mirrors the first. A comparison is level when the ranges of the two engines meet. The rule of this Mac asks for four processes of each arm in a comparison. This study keeps two for each point, the number that the maintainer chose, and covers many points instead.

# How LWIE and oMLX are compared

[Return to the index](README.md) · [Commands](reproduce.md)

The study keeps the prompts, the output budget of 1,024 tokens, the memory readings and the rule for accepting a process of the [Qwen3.5 series of the beta](../omnicoder-m5-pro-v5/method.md). Every request runs at temperature 0.

## The same condition for every engine

**[steady.py](../../steady.md) holds the fan at its maximum for every engine, LWIE and oMLX alike, and waits for the same cool GPU before each process of either.** It records clock, temperature and fan. A process whose timed request broke the rule is refused, listed in the report and run again.

**Both engines answer the same short request before the timed one.** It loads oMLX's model and lets both prepare their first tokens. The timed request follows about 9 ms later, the pause that oMLX's client leaves. In LWIE a [changed runner](protocol/beside.py) does the same. The [comparison with llama.cpp](../omnicoder-m5-pro-v5/method.md) measures 0.59.3-beta, before the changes of the prompt path, and times the first request of a process. So LWIE's values of the two reports differ, and each belongs beside the engine of its own report.

## Rounds

| Engine | Rounds at each point | When |
| --- | ---: | --- |
| LWIE 0.59.18-beta | 2 | 31 December 2026, the second in the opposite order of arms, except at 10K of code |
| oMLX, default memory limit | 2 to 5 | 30 and 31 December 2026, in four sessions |
| oMLX, raised memory limit | 2 from 90K without MTP and from 60K with MTP, 1 below | 30 and 31 December 2026 |

oMLX, its weights, its settings, the prompts and the measuring rule are the same in all sessions, so every accepted process counts. The table of [every value](data/results/cells.csv) has the rounds of each point. Below those lengths the raised limit has one round, because the default one leaves the prompt at full speed there.

## Arms

| Arm | Build and settings |
| --- | --- |
| LWIE without MTP | LWIE without a prediction head |
| LWIE, adaptive MTP | LWIE as an application loads it, with the head beside the model. It chooses the number of drafts |
| oMLX, without and with adaptive MTP | 0.8.10.dev1, commit `f3787d13`, built from source with all its native kernels. It chooses the number of drafts |
| oMLX, raised memory limit, without and with adaptive MTP | The same with `--memory-guard aggressive` |

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass.

## Cases

Coding prompts of 10K to 110K tokens in steps of 10K, one of 125K, and with MTP a prose and a conversation prompt of 10K. One request at a time. Several requests at once stay outside this study.

## A process of oMLX

Each process starts `omlx serve` with a new home folder, sends a short unrelated request that loads the model, then sends the prompt once to `/v1/completions` as a stream. Its SSD cache is off (`--no-cache`) and the reply reports zero cached tokens. The request asks for temperature 0, no penalties and `ignore_eos`. The other settings are its defaults, with SpecPrefill and DFlash off. With MTP, `mtp_enabled` is on for the model.

## The values of oMLX

oMLX ran with two memory limits: its default one, and the higher one of `--memory-guard aggressive`, a documented option of its command line and of its settings page. The charts and the tables of speed and memory take the better value of the two for each cell, the median of that limit's rounds. So LWIE stands beside the best finished result of oMLX, and every length has a value. Their speeds lie close together up to 50K. In the charts of the repository README the default limit gives the generation speed at 40K, 60K, 70K and 100K and the whole request at 40K, and the higher one gives the rest. [Every value](data/results/cells.csv) of both is in the data.

With the default limit oMLX makes its prompt blocks smaller when its memory guard sees little room, which happens on a Mac of 24 GB from 60K with MTP and from 90K without it. At 125K with MTP it ended the request with an error in both rounds, after 327.98 and 253.76 seconds, so the values of that length with MTP come from the higher limit, its larger memory among them. A point counts only if all its rounds came to their end. In the first session the program stopped at that request, in process 50. It was changed there to record the outcome and to keep oMLX's error lines, and the series went on with the next process. How a request is sent and timed stayed the same, and the reader gives the same values for the 49 processes before it.

## Differences between both engines

- **Weights.** LWIE reads GGUF Q8_0. oMLX reads MLX affine 8 bits in groups of 64. [convert.py](weights/convert.py) makes them from the original weights, because oMLX hands GGUF files to Splash.
- **Prediction head.** The weights of OmniCoder-9B come without one. LWIE and oMLX both use the one of Qwen3.5-9B, in 8 bits each. [head.py](weights/head.py) makes oMLX's. A person who downloads OmniCoder for oMLX has MTP off.
- **Prompt.** oMLX takes text alone. It reads up to 84 tokens fewer than the token IDs that LWIE receives, because the text splits in another way. The table of [every value](data/results/cells.csv) has both counts.
- **Path of the request.** The client times oMLX through its HTTP service, which includes splitting the text into tokens. The runner times LWIE through its SDK with token IDs.
- **Reply.** The coding prompts ask for a repetitive list, so both engines accept nearly every draft. The prose and conversation prompts show other texts.
- **Memory limit.** oMLX watches the memory of the Mac and LWIE sets aside the whole context at the start. [The values of oMLX](#the-values-of-omlx) has the two limits.

## Reading the values

Each point is the median of its rounds, and its line joins the lowest and the highest. With two rounds the median is their midpoint. A comparison is level when the ranges of the two engines meet. The first token is the first text of the stream. The rate counts the 1,023 tokens after it. The rule of this Mac asks for four processes of each arm in a comparison. This study keeps at least two for each point, and one for the higher limit of oMLX below 90K without MTP and below 60K with it. In the charts of the repository README the values of oMLX at 10K, 20K, 30K and 50K rest on one process, and so do its values for prose and conversation. The smallest lead of LWIE, 0.1% in the generation of prose, is one of these.

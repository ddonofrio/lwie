# How the four engines are joined

[Return to the index](README.md) · [Report](report.md)

The report draws LWIE, llama.cpp, oMLX and Splash in the same charts. It takes each value from the published data of the comparison of LWIE with that engine, and measures nothing itself. All three comparisons ran on the same Mac mini with Apple M5 Pro and 24 GiB, on macOS 27.2.1 (26B131).

## The engines ran different models

| Engine | Model | Weights |
| --- | --- | --- |
| llama.cpp | OmniCoder-9B, of the Qwen3.5 family | GGUF Q8_0 |
| oMLX | OmniCoder-9B | MLX affine 8 bits |
| Splash | Qwen4-35B-A3B | GGUF UD-IQ4_XS |
| LWIE | Both: OmniCoder-9B beside llama.cpp and oMLX, Qwen4-35B-A3B beside Splash | The GGUF file of each |

The charts of the four engines show each engine once, with the model it ran named beside it: llama.cpp and oMLX with OmniCoder-9B, Splash and LWIE with Qwen4-35B-A3B. LWIE and Splash share a model there. The distance from LWIE to llama.cpp and oMLX in those charts joins two things, the engine and the model. The tables of the report and the charts of each comparison have LWIE beside llama.cpp and oMLX on OmniCoder-9B itself, and those are the comparisons between engines alone.

The charts of memory are apart: they show the three engines that ran OmniCoder-9B, LWIE among them, because the Splash study reads another quantity.

## Where each value comes from

| Values | Study | Read from |
| --- | --- | --- |
| llama.cpp | [Qwen3.5 of the beta beside llama.cpp](../omnicoder-m5-pro-v5/method.md) | `data/results/cells.csv`, the first request of each process |
| oMLX, and LWIE on Qwen3.5 | [OmniCoder in LWIE and oMLX](../omnicoder-omlx-m5-pro/method.md) | `data/results/cells.csv` |
| Splash, and LWIE on Qwen4 | [The beta and Splash on Qwen4-35B-A3B](../qwen4-beside-splash-v2/report.md), with its [method](../../qwen4-comparison.md) | The CSV files of `charts/` |

The [report](report.md) names the version of each engine, and its tests check that the values equal the published ones.

## One value of LWIE on Qwen3.5

LWIE on OmniCoder-9B was measured in two studies, beside llama.cpp and beside oMLX. The tables and the charts of memory show one value of it, that of the newest measured version, and its table of engines names the study. The two studies differ in two ways, and both act on the time to the first token:

- **Version.** The newer version reads a prompt sooner than the one measured beside llama.cpp.
- **Start of the timed request.** Beside oMLX both engines answer a short request before the timed one, which loads oMLX's model. Beside llama.cpp the timed request is the first one of the process.

So a difference between LWIE and llama.cpp in this report joins the two engines, the two versions of LWIE and the two starts. The [report of the comparison with llama.cpp](../omnicoder-m5-pro-v5/report.md) has both engines under one start and one version of LWIE. Generation speed is measured after the first token in both studies.

## What the three studies share

- **The machine.** High Power mode. [steady.py](../../steady.md) holds the fan at its maximum for every engine and waits for the same cool GPU before each process. It records clock, temperature and fan, and a process whose timed request broke its rule is refused and run again.
- **The request.** One request at a time. A reply has 1,024 tokens. The requests on Qwen3.5 and those by length on Qwen4 run at temperature 0.
- **The values.** Generation speed counts the tokens after the first one. The first token is the first text of the reply. The whole request is the prompt and the reply.

## Higher is better in the charts of speed

The charts of the four engines show every speed so that the higher value is the better one. Two of them turn a measured time into a rate, and the tables keep the times in seconds:

- **Prompt reading speed** is the length of the prompt in tokens divided by the time to the first token. The length is the nominal one of the prompt, the same for every engine.
- **Whole requests per hour** is 3,600 divided by the seconds of the whole request, the prompt and a reply of 1,024 tokens.

The chart of LWIE's lead gives how much higher LWIE's rate is than the other engine's. Each of these charts shows every engine once, with its drafts on. The values without drafts are in the tables and in the charts of each comparison.

## What differs

| | llama.cpp | oMLX | Splash |
| --- | --- | --- | --- |
| Rounds behind a value | 2 mirrored rounds of each engine | LWIE 2, oMLX 2 to 5, oMLX with its raised memory limit 1 to 2 | 8 replies of each engine in 4 processes, in mirrored order |
| Value and its line | Midpoint of the rounds, lowest and highest | Median of the rounds, lowest and highest | Median of the replies, lowest and highest median of a process |
| Drafts of the rival | MTP with 4 drafts | Its own adaptive MTP | The draft of its own launch |
| Drafts of LWIE | Adaptive MTP, its default | Adaptive MTP, its default | DFlash2, its default |
| Prompts | Coding prompts of 10K to 125K tokens, prose and conversation of 10K | The same prompts | Short prompts, new texts of 64 to 129,000 tokens, second turns, rewritten texts |
| Memory | Wired memory of the Mac above its level before the process | The same | Peak of the process, and wired memory of the whole Mac |

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. OmniCoder-9B comes without a prediction head, and every engine uses the one of Qwen3.5-9B.

The three ways to read memory give different quantities, so the charts of memory hold Qwen3.5 alone and the values of Qwen4 are in the tables.

## The values of oMLX

oMLX ran with two memory limits, its default one and the higher one of `--memory-guard aggressive`. Each value of oMLX is the better one of the two for its cell, as in [its own report](../omnicoder-omlx-m5-pro/method.md#the-values-of-omlx), which explains both limits. With the default limit oMLX ended the request of 125K with MTP with an error in both rounds, so its values of that length with MTP come from the higher limit.

## The length of the first charts

The first charts show the four engines at one prompt length, the one at which all four have a value: llama.cpp and oMLX have coding prompts of 10K to 125K tokens in steps of 10K, and Splash and LWIE on Qwen4 have new texts of 4,000, 32,000, 100,000 and 129,000 tokens. The program finds the length from the values. In the charts by length LWIE and Splash have those four points.

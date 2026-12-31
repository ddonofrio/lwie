# LWIE beside llama.cpp, oMLX and Splash

Four inference engines on one Mac mini with Apple M5 Pro and 24 GiB, macOS 27.2.1: LWIE, [llama.cpp](https://github.com/ggml-org/llama.cpp), [oMLX](https://github.com/jundot/omlx) and Splash. This report joins the values of the three closed comparisons of LWIE with each of them. It measures nothing itself.

[Method](method.md) · [How to rebuild it](README.md#rebuild)

**The engines ran different models.** llama.cpp and oMLX ran OmniCoder-9B in 8 bits, a model of the Qwen3.5 family. Splash ran Qwen4-35B-A3B. LWIE ran both. The charts of the four engines show each engine once, with its drafts on and with the model named beside it: llama.cpp and oMLX with OmniCoder-9B, and Splash and LWIE with Qwen4-35B-A3B. So in those charts LWIE and Splash share a model, and the distance from LWIE to llama.cpp and oMLX joins the engine and the model. The [tables](#qwen35-in-numbers-lwie-llamacpp-and-omlx) and the [charts of each comparison](#every-chart-of-the-three-comparisons) have LWIE beside llama.cpp and oMLX on OmniCoder-9B itself.

| Engine | Version | Model and weights | Drafts | Source of its values |
| --- | --- | --- | --- | --- |
| LWIE on Qwen3.5 | 0.59.18-beta | OmniCoder-9B, GGUF Q8_0 | Adaptive MTP, its default | Beside each engine, the comparison with that engine: [llama.cpp](../omnicoder-m5-pro-v6/report.md), 2 rounds, and [oMLX](../omnicoder-omlx-m5-pro/report.md), 2 rounds |
| llama.cpp | `7b923e60` | OmniCoder-9B, GGUF Q8_0 | MTP with 4 drafts | [Comparison with llama.cpp](../omnicoder-m5-pro-v6/report.md), 3 rounds |
| oMLX | 0.8.10.dev1 | OmniCoder-9B, MLX 8 bits | Its own adaptive MTP | [Comparison with oMLX](../omnicoder-omlx-m5-pro/report.md), 2 to 5 rounds |
| Splash | 1.9.1 | Qwen4-35B-A3B, UD-IQ4_XS | The draft of its own launch | [Comparison with Splash](../qwen4-beside-splash-v2/report.md), 8 replies in 4 processes |
| LWIE on Qwen4 | 0.59.3-beta | Qwen4-35B-A3B, UD-IQ4_XS | DFlash2 | The same. [Its values stand for 0.59.18-beta](../qwen4-beside-splash-v2/report.md) |

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. Every reply has 1,024 tokens, and each engine answers one request at a time. The fan is at its maximum for every engine. Each value is the median of its rounds or replies, and its line joins the lowest and the highest.

LWIE on Qwen3.5 was measured twice at this version, beside llama.cpp and beside oMLX. The two comparisons time different requests: beside llama.cpp the first request of a new process, for both engines, and beside oMLX the request after a short one. So the tables have LWIE's values of each comparison beside the engine of that comparison alone. The [method](method.md#two-values-of-lwie-on-qwen35) states it.

## The four engines at one prompt length

A prompt of 100,000 tokens, the length at which all four engines have a value. Higher is better in every chart of speed: the charts show the time to the first token as the prompt tokens read in a second, and the time of the whole request as the requests finished in an hour. The tables have the times in seconds.

### Generation speed

**Figure 1. Generation speed: LWIE beside llama.cpp, oMLX and Splash**

![Generation speed: LWIE beside llama.cpp, oMLX and Splash](figures/engines-lead-generation.png)

[CSV](figures/engines-lead-generation.csv) · [SVG](figures/engines-lead-generation.svg)

### Prompt reading speed

**Figure 2. Prompt reading speed: LWIE beside llama.cpp, oMLX and Splash**

![Prompt reading speed: LWIE beside llama.cpp, oMLX and Splash](figures/engines-lead-first-token.png)

[CSV](figures/engines-lead-first-token.csv) · [SVG](figures/engines-lead-first-token.svg)

### Whole requests per hour

**Figure 3. Whole requests per hour: LWIE beside llama.cpp, oMLX and Splash**

![Whole requests per hour: LWIE beside llama.cpp, oMLX and Splash](figures/engines-lead-request.png)

[CSV](figures/engines-lead-request.csv) · [SVG](figures/engines-lead-request.svg)

## The four engines by prompt length

Coding prompts of 10K to 125K tokens in llama.cpp and oMLX, and new texts of 4,000, 32,000, 100,000 and 129,000 tokens in Splash and LWIE.

### Generation speed

**Figure 4. Generation speed by prompt length**

![Generation speed by prompt length](figures/engines-generation-by-length.png)

[CSV](figures/engines-generation-by-length.csv) · [SVG](figures/engines-generation-by-length.svg)

### Prompt reading speed

**Figure 5. Prompt reading speed by prompt length**

![Prompt reading speed by prompt length](figures/engines-first-token-by-length.png)

[CSV](figures/engines-first-token-by-length.csv) · [SVG](figures/engines-first-token-by-length.svg)

### Whole requests per hour

**Figure 6. Whole requests per hour by prompt length**

![Whole requests per hour by prompt length](figures/engines-request-by-length.png)

[CSV](figures/engines-request-by-length.csv) · [SVG](figures/engines-request-by-length.svg)

### How much faster LWIE is

At the prompt of 100,000 tokens.

**Figure 7. How much faster LWIE is than each engine**

![How much faster LWIE is than each engine](figures/engines-lead-by-length.png)

[CSV](figures/engines-lead-by-length.csv) · [SVG](figures/engines-lead-by-length.svg)

### Generation speed by kind of text

**Figure 8. Generation speed by kind of text**

![Generation speed by kind of text](figures/engines-texts-generation.png)

[CSV](figures/engines-texts-generation.csv) · [SVG](figures/engines-texts-generation.svg)

## Memory

The three engines that ran OmniCoder-9B, LWIE among them, with MTP. The memory is the wired memory of the Mac above its level before the process. LWIE sets aside the memory of a context of 131,072 tokens for a prompt of any length, and oMLX's grows with the prompt. LWIE's line is the one of its comparison with oMLX, and the tables have its memory in each comparison. On Qwen4 the Splash study reads the peak of the process and the wired memory of the whole Mac, which are other quantities, so they are in the [tables](#qwen4-lwie-and-splash) alone.

**Figure 9. Memory while the prompt is read, peak**

![Memory while the prompt is read, peak](figures/engines-memory-prompt-by-length.png)

[CSV](figures/engines-memory-prompt-by-length.csv) · [SVG](figures/engines-memory-prompt-by-length.svg)

**Figure 10. Memory while the reply is written, peak**

![Memory while the reply is written, peak](figures/engines-memory-reply-by-length.png)

[CSV](figures/engines-memory-reply-by-length.csv) · [SVG](figures/engines-memory-reply-by-length.svg)

## Qwen3.5 in numbers: LWIE, llama.cpp and oMLX

OmniCoder-9B in 8 bits. The percentage beside a rival is the change of LWIE against it. LWIE is 0.59.18-beta in both comparisons.

### LWIE and llama.cpp

Both engines answer the timed request as the first one of a new process, so the time to the first token and the whole request hold what a first request costs each engine.

**Generation speed (tokens/s). Without drafts**

| Prompt | LWIE | llama.cpp |
| --- | ---: | ---: |
| 10K | 31.81 | 30.61 (+3.9%) |
| 20K | 30.61 | 29.26 (+4.6%) |
| 30K | 29.46 | 28.01 (+5.2%) |
| 40K | 28.35 | 26.78 (+5.8%) |
| 50K | 27.34 | 25.67 (+6.5%) |
| 60K | 26.39 | 24.55 (+7.5%) |
| 70K | 25.50 | 23.58 (+8.1%) |
| 80K | 24.69 | 22.58 (+9.3%) |
| 90K | 23.90 | 21.73 (+10.0%) |
| 100K | 23.10 | 20.86 (+10.8%) |
| 110K | 22.47 | 20.03 (+12.2%) |
| 125K | 21.50 | 18.89 (+13.8%) |

**Generation speed (tokens/s). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts |
| --- | ---: | ---: |
| 10K | 131.4 | 78.82 (+66.7%) |
| 20K | 127.2 | 72.85 (+74.6%) |
| 30K | 123.2 | 67.78 (+81.8%) |
| 40K | 120.4 | 63.10 (+90.9%) |
| 50K | 117.5 | 59.12 (+98.7%) |
| 60K | 114.4 | 55.38 (+106.6%) |
| 70K | 112.3 | 52.25 (+114.9%) |
| 80K | 108.2 | 49.24 (+119.8%) |
| 90K | 106.6 | 46.66 (+128.4%) |
| 100K | 103.7 | 44.31 (+134.1%) |
| 110K | 103.4 | 42.08 (+145.8%) |
| 125K | 99.47 | 39.16 (+154.0%) |
| 10K prose | 50.95 | 40.40 (+26.1%) |
| 10K conversation | 51.09 | 37.41 (+36.6%) |

**Time to first token (s). Without drafts**

| Prompt | LWIE | llama.cpp |
| --- | ---: | ---: |
| 10K | 6.12 | 9.48 (-35.5%) |
| 20K | 12.59 | 20.43 (-38.4%) |
| 30K | 19.67 | 32.91 (-40.2%) |
| 40K | 27.44 | 47.06 (-41.7%) |
| 50K | 35.77 | 62.90 (-43.1%) |
| 60K | 44.94 | 80.42 (-44.1%) |
| 70K | 54.45 | 99.65 (-45.4%) |
| 80K | 64.66 | 120.5 (-46.3%) |
| 90K | 75.65 | 143.3 (-47.2%) |
| 100K | 87.34 | 167.4 (-47.8%) |
| 110K | 99.78 | 193.3 (-48.4%) |
| 125K | 121.3 | 235.4 (-48.5%) |

**Time to first token (s). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts |
| --- | ---: | ---: |
| 10K | 6.14 | 10.36 (-40.8%) |
| 20K | 12.66 | 22.35 (-43.3%) |
| 30K | 19.72 | 36.10 (-45.4%) |
| 40K | 27.51 | 51.63 (-46.7%) |
| 50K | 35.82 | 69.10 (-48.2%) |
| 60K | 44.99 | 88.49 (-49.2%) |
| 70K | 54.50 | 109.7 (-50.3%) |
| 80K | 64.70 | 132.8 (-51.3%) |
| 90K | 75.64 | 157.7 (-52.0%) |
| 100K | 87.49 | 185.0 (-52.7%) |
| 110K | 99.87 | 213.6 (-53.3%) |
| 125K | 121.2 | 260.5 (-53.5%) |
| 10K prose | 6.16 | 10.37 (-40.6%) |
| 10K conversation | 6.17 | 10.37 (-40.5%) |

**Whole request (s). Without drafts**

| Prompt | LWIE | llama.cpp |
| --- | ---: | ---: |
| 10K | 38.28 | 42.91 (-10.8%) |
| 20K | 46.01 | 55.40 (-16.9%) |
| 30K | 54.40 | 69.45 (-21.7%) |
| 40K | 63.52 | 85.27 (-25.5%) |
| 50K | 73.19 | 102.7 (-28.8%) |
| 60K | 83.70 | 122.1 (-31.5%) |
| 70K | 94.57 | 143.0 (-33.9%) |
| 80K | 106.1 | 165.8 (-36.0%) |
| 90K | 118.5 | 190.4 (-37.8%) |
| 100K | 131.6 | 216.4 (-39.2%) |
| 110K | 145.3 | 244.3 (-40.5%) |
| 125K | 168.8 | 289.5 (-41.7%) |

**Whole request (s). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts |
| --- | ---: | ---: |
| 10K | 13.92 | 23.34 (-40.4%) |
| 20K | 20.70 | 36.39 (-43.1%) |
| 30K | 28.02 | 51.20 (-45.3%) |
| 40K | 36.01 | 67.86 (-46.9%) |
| 50K | 44.53 | 86.40 (-48.5%) |
| 60K | 53.93 | 106.9 (-49.6%) |
| 70K | 63.61 | 129.3 (-50.8%) |
| 80K | 74.15 | 153.6 (-51.7%) |
| 90K | 85.24 | 179.6 (-52.5%) |
| 100K | 97.35 | 208.0 (-53.2%) |
| 110K | 109.8 | 238.0 (-53.9%) |
| 125K | 131.5 | 286.7 (-54.1%) |
| 10K prose | 26.24 | 35.70 (-26.5%) |
| 10K conversation | 26.19 | 37.71 (-30.5%) |

**Memory while the prompt is read, peak (GiB). Without drafts**

| Prompt | LWIE | llama.cpp |
| --- | ---: | ---: |
| 10K | 12.42 | 12.64 (-1.7%) |
| 20K | 12.43 | 12.72 (-2.3%) |
| 30K | 12.53 | 12.72 (-1.5%) |
| 40K | 12.47 | 12.72 (-2.0%) |
| 50K | 12.49 | 12.72 (-1.9%) |
| 60K | 12.54 | 12.72 (-1.5%) |
| 70K | 12.53 | 12.73 (-1.5%) |
| 80K | 12.54 | 12.73 (-1.5%) |
| 90K | 12.53 | 12.76 (-1.8%) |
| 100K | 12.55 | 12.73 (-1.4%) |
| 110K | 12.57 | 12.74 (-1.3%) |
| 125K | 12.62 | 12.75 (-1.0%) |

**Memory while the prompt is read, peak (GiB). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts |
| --- | ---: | ---: |
| 10K | 13.36 | 13.74 (-2.8%) |
| 20K | 13.27 | 13.84 (-4.1%) |
| 30K | 13.36 | 13.84 (-3.4%) |
| 40K | 13.42 | 13.84 (-3.0%) |
| 50K | 13.44 | 13.85 (-3.0%) |
| 60K | 13.34 | 13.85 (-3.7%) |
| 70K | 13.43 | 13.84 (-3.0%) |
| 80K | 13.44 | 13.84 (-2.9%) |
| 90K | 13.55 | 13.84 (-2.1%) |
| 100K | 13.42 | 13.85 (-3.1%) |
| 110K | 13.47 | 13.89 (-3.0%) |
| 125K | 13.56 | 13.85 (-2.1%) |
| 10K prose | 13.32 | 13.82 (-3.7%) |
| 10K conversation | 13.33 | 13.74 (-3.0%) |

**Memory while the reply is written, peak (GiB). Without drafts**

| Prompt | LWIE | llama.cpp |
| --- | ---: | ---: |
| 10K | 12.52 | 12.72 (-1.6%) |
| 20K | 12.54 | 12.66 (-1.0%) |
| 30K | 12.45 | 12.68 (-1.8%) |
| 40K | 12.45 | 12.73 (-2.2%) |
| 50K | 12.47 | 12.73 (-2.0%) |
| 60K | 12.47 | 12.72 (-2.0%) |
| 70K | 12.52 | 12.72 (-1.6%) |
| 80K | 12.51 | 12.73 (-1.7%) |
| 90K | 12.50 | 12.73 (-1.8%) |
| 100K | 12.66 | 12.73 (-0.5%) |
| 110K | 12.54 | 12.73 (-1.5%) |
| 125K | 12.48 | 12.73 (-2.0%) |

**Memory while the reply is written, peak (GiB). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts |
| --- | ---: | ---: |
| 10K | 13.31 | 13.75 (-3.2%) |
| 20K | 13.25 | 13.84 (-4.3%) |
| 30K | 13.35 | 13.74 (-2.9%) |
| 40K | 13.32 | 13.83 (-3.7%) |
| 50K | 13.31 | 13.84 (-3.8%) |
| 60K | 13.28 | 13.76 (-3.6%) |
| 70K | 13.30 | 13.84 (-3.9%) |
| 80K | 13.36 | 13.84 (-3.5%) |
| 90K | 13.31 | 13.83 (-3.8%) |
| 100K | 13.35 | 13.74 (-2.9%) |
| 110K | 13.34 | 13.85 (-3.7%) |
| 125K | 13.46 | 13.84 (-2.7%) |
| 10K prose | 13.37 | 13.74 (-2.7%) |
| 10K conversation | 13.36 | 13.85 (-3.5%) |

### LWIE and oMLX

Both engines answer a short request before the timed one. Each value of oMLX is the better one of its two memory limits.

**Generation speed (tokens/s). Without drafts**

| Prompt | LWIE | oMLX |
| --- | ---: | ---: |
| 10K | 31.81 | 31.23 (+1.9%) |
| 20K | 30.60 | 30.04 (+1.9%) |
| 30K | 29.45 | 29.12 (+1.1%) |
| 40K | 28.33 | 28.12 (+0.8%) |
| 50K | 27.35 | 27.07 (+1.0%) |
| 60K | 26.42 | 26.21 (+0.8%) |
| 70K | 25.53 | 25.28 (+1.0%) |
| 80K | 24.69 | 24.37 (+1.3%) |
| 90K | 23.89 | 23.53 (+1.5%) |
| 100K | 23.06 | 22.69 (+1.6%) |
| 110K | 22.48 | 21.88 (+2.8%) |
| 125K | 21.51 | 20.68 (+4.0%) |

**Generation speed (tokens/s). With drafts**

| Prompt | LWIE · adaptive MTP | oMLX · adaptive MTP |
| --- | ---: | ---: |
| 10K | 131.4 | 97.24 (+35.1%) |
| 20K | 127.8 | 88.92 (+43.7%) |
| 30K | 123.2 | 80.93 (+52.2%) |
| 40K | 120.4 | 73.13 (+64.7%) |
| 50K | 117.5 | 67.89 (+73.1%) |
| 60K | 114.4 | 63.19 (+81.1%) |
| 70K | 112.3 | 58.55 (+91.8%) |
| 80K | 107.8 | 54.77 (+96.9%) |
| 90K | 106.4 | 51.71 (+105.8%) |
| 100K | 104.4 | 49.11 (+112.7%) |
| 110K | 103.5 | 46.46 (+122.7%) |
| 125K | 99.45 | 41.94 (+137.2%) |
| 10K prose | 51.21 | 51.18 (+0.1%) |
| 10K conversation | 50.91 | 50.27 (+1.3%) |

**Time to first token (s). Without drafts**

| Prompt | LWIE | oMLX |
| --- | ---: | ---: |
| 10K | 6.06 | 6.33 (-4.3%) |
| 20K | 12.52 | 13.27 (-5.7%) |
| 30K | 19.62 | 20.89 (-6.1%) |
| 40K | 27.39 | 29.29 (-6.5%) |
| 50K | 35.71 | 38.40 (-7.0%) |
| 60K | 44.88 | 48.25 (-7.0%) |
| 70K | 54.36 | 58.84 (-7.6%) |
| 80K | 64.61 | 70.13 (-7.9%) |
| 90K | 75.59 | 82.28 (-8.1%) |
| 100K | 87.37 | 95.08 (-8.1%) |
| 110K | 99.65 | 108.6 (-8.3%) |
| 125K | 121.1 | 130.4 (-7.1%) |

**Time to first token (s). With drafts**

| Prompt | LWIE · adaptive MTP | oMLX · adaptive MTP |
| --- | ---: | ---: |
| 10K | 6.05 | 6.56 (-7.9%) |
| 20K | 12.53 | 13.86 (-9.6%) |
| 30K | 19.64 | 21.93 (-10.5%) |
| 40K | 27.40 | 30.92 (-11.4%) |
| 50K | 35.72 | 40.75 (-12.3%) |
| 60K | 44.89 | 51.38 (-12.6%) |
| 70K | 54.41 | 62.84 (-13.4%) |
| 80K | 64.65 | 75.10 (-13.9%) |
| 90K | 75.59 | 88.22 (-14.3%) |
| 100K | 87.36 | 102.3 (-14.6%) |
| 110K | 99.80 | 117.3 (-14.9%) |
| 125K | 121.3 | 141.2 (-14.1%) |
| 10K prose | 6.04 | 6.56 (-7.9%) |
| 10K conversation | 6.04 | 6.56 (-7.9%) |

**Whole request (s). Without drafts**

| Prompt | LWIE | oMLX |
| --- | ---: | ---: |
| 10K | 38.22 | 39.08 (-2.2%) |
| 20K | 45.96 | 47.33 (-2.9%) |
| 30K | 54.35 | 56.02 (-3.0%) |
| 40K | 63.50 | 65.67 (-3.3%) |
| 50K | 73.12 | 76.19 (-4.0%) |
| 60K | 83.60 | 87.28 (-4.2%) |
| 70K | 94.43 | 99.32 (-4.9%) |
| 80K | 106.0 | 112.1 (-5.4%) |
| 90K | 118.4 | 125.8 (-5.8%) |
| 100K | 131.7 | 140.2 (-6.0%) |
| 110K | 145.2 | 155.4 (-6.6%) |
| 125K | 168.7 | 179.9 (-6.3%) |

**Whole request (s). With drafts**

| Prompt | LWIE · adaptive MTP | oMLX · adaptive MTP |
| --- | ---: | ---: |
| 10K | 13.83 | 17.09 (-19.1%) |
| 20K | 20.54 | 25.37 (-19.1%) |
| 30K | 27.94 | 34.57 (-19.2%) |
| 40K | 35.90 | 44.91 (-20.1%) |
| 50K | 44.43 | 55.83 (-20.4%) |
| 60K | 53.83 | 67.63 (-20.4%) |
| 70K | 63.52 | 80.73 (-21.3%) |
| 80K | 74.13 | 93.78 (-20.9%) |
| 90K | 85.20 | 108.0 (-21.1%) |
| 100K | 97.16 | 123.2 (-21.1%) |
| 110K | 109.7 | 139.3 (-21.2%) |
| 125K | 131.5 | 165.6 (-20.6%) |
| 10K prose | 26.01 | 26.55 (-2.0%) |
| 10K conversation | 26.13 | 26.91 (-2.9%) |

**Memory while the prompt is read, peak (GiB). Without drafts**

| Prompt | LWIE | oMLX |
| --- | ---: | ---: |
| 10K | 12.42 | 10.90 (+14.0%) |
| 20K | 12.48 | 11.21 (+11.3%) |
| 30K | 12.50 | 11.52 (+8.5%) |
| 40K | 12.50 | 11.85 (+5.4%) |
| 50K | 12.55 | 12.13 (+3.5%) |
| 60K | 12.54 | 12.45 (+0.7%) |
| 70K | 12.53 | 12.76 (-1.8%) |
| 80K | 12.54 | 13.15 (-4.6%) |
| 90K | 12.49 | 13.09 (-4.6%) |
| 100K | 12.73 | 13.13 (-3.1%) |
| 110K | 12.62 | 13.51 (-6.6%) |
| 125K | 12.62 | 13.87 (-9.0%) |

**Memory while the prompt is read, peak (GiB). With drafts**

| Prompt | LWIE · adaptive MTP | oMLX · adaptive MTP |
| --- | ---: | ---: |
| 10K | 13.34 | 11.61 (+14.8%) |
| 20K | 13.42 | 11.92 (+12.6%) |
| 30K | 13.35 | 12.31 (+8.4%) |
| 40K | 13.43 | 12.75 (+5.3%) |
| 50K | 13.40 | 13.10 (+2.3%) |
| 60K | 13.43 | 13.30 (+1.0%) |
| 70K | 13.42 | 13.48 (-0.5%) |
| 80K | 13.44 | 13.60 (-1.2%) |
| 90K | 13.44 | 13.84 (-2.9%) |
| 100K | 13.43 | 13.86 (-3.2%) |
| 110K | 13.49 | 13.63 (-1.0%) |
| 125K | 13.56 | 15.99 (-15.2%) |
| 10K prose | 13.32 | 11.59 (+15.0%) |
| 10K conversation | 13.41 | 11.61 (+15.5%) |

**Memory while the reply is written, peak (GiB). Without drafts**

| Prompt | LWIE | oMLX |
| --- | ---: | ---: |
| 10K | 12.51 | 10.17 (+23.0%) |
| 20K | 12.47 | 11.13 (+12.0%) |
| 30K | 12.46 | 11.72 (+6.3%) |
| 40K | 12.50 | 13.05 (-4.2%) |
| 50K | 12.51 | 12.27 (+1.9%) |
| 60K | 12.50 | 11.93 (+4.8%) |
| 70K | 12.51 | 11.50 (+8.8%) |
| 80K | 12.52 | 11.85 (+5.7%) |
| 90K | 12.47 | 12.19 (+2.3%) |
| 100K | 12.66 | 12.60 (+0.5%) |
| 110K | 12.53 | 12.94 (-3.2%) |
| 125K | 12.50 | 13.45 (-7.0%) |

**Memory while the reply is written, peak (GiB). With drafts**

| Prompt | LWIE · adaptive MTP | oMLX · adaptive MTP |
| --- | ---: | ---: |
| 10K | 13.29 | 11.07 (+20.1%) |
| 20K | 13.34 | 12.09 (+10.4%) |
| 30K | 13.30 | 13.17 (+1.0%) |
| 40K | 13.30 | 14.32 (-7.1%) |
| 50K | 13.37 | 13.71 (-2.5%) |
| 60K | 13.35 | 13.17 (+1.4%) |
| 70K | 13.30 | 13.13 (+1.3%) |
| 80K | 13.30 | 13.66 (-2.6%) |
| 90K | 13.31 | 14.11 (-5.7%) |
| 100K | 13.30 | 14.56 (-8.7%) |
| 110K | 13.32 | 14.18 (-6.1%) |
| 125K | 13.34 | 15.67 (-14.9%) |
| 10K prose | 13.30 | 10.92 (+21.8%) |
| 10K conversation | 13.41 | 10.92 (+22.8%) |

## Qwen4: LWIE and Splash

Qwen4-35B-A3B. The percentage beside Splash is the change of LWIE against it. The replies that repeat their request stand apart, as in the report of that study: an engine can guess such a reply from the request at almost no cost.

**Short prompts, temperature 1.0**

| Prompt | LWIE · Generation (tokens/s) | Splash · Generation (tokens/s) | LWIE · First token (s) | Splash · First token (s) | LWIE · Whole request (s) | Splash · Whole request (s) | LWIE · Peak of the process (GB) | Splash · Peak of the process (GB) | LWIE · Wired memory of the Mac (GB) | Splash · Wired memory of the Mac (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` | 161.1 | 109.2 (+47.5%) | 0.092 | 0.495 (-81.4%) | 6.44 | 9.96 (-35.3%) | 18.82 | 18.06 (+4.2%) | 18.39 | 17.01 (+8.1%) |
| `code-new` | 182.1 | 113.2 (+60.8%) | 0.084 | 0.517 (-83.8%) | 5.71 | 9.56 (-40.3%) | 18.82 | 18.13 (+3.8%) | 18.44 | 17.13 (+7.7%) |
| `prose` | 136.9 | 102.3 (+33.8%) | 0.085 | 0.328 (-74.1%) | 7.56 | 10.37 (-27.1%) | 18.82 | 18.07 (+4.2%) | 18.39 | 17.10 (+7.6%) |
| `prose-new` | 148.1 | 104.4 (+41.9%) | 0.079 | 0.505 (-84.4%) | 6.99 | 10.29 (-32.1%) | 18.83 | 18.03 (+4.4%) | 18.48 | 17.19 (+7.5%) |

**Short prompts, temperature 0**

| Prompt | LWIE · Generation (tokens/s) | Splash · Generation (tokens/s) | LWIE · First token (s) | Splash · First token (s) | LWIE · Whole request (s) | Splash · Whole request (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` | 162.9 | 122.2 (+33.2%) | 0.090 | 0.550 (-83.6%) | 6.37 | 8.90 (-28.5%) |
| `code-new` | 192.6 | 124.8 (+54.3%) | 0.083 | 0.490 (-83.1%) | 5.39 | 8.68 (-37.9%) |
| `prose` | 135.9 | 109.1 (+24.6%) | 0.087 | 0.529 (-83.6%) | 7.62 | 9.91 (-23.1%) |
| `prose-new` | 145.9 | 115.7 (+26.1%) | 0.089 | 0.556 (-83.9%) | 7.10 | 9.42 (-24.6%) |

**New texts of 64 to 1,024 tokens**

| Prompt | LWIE · Generation (tokens/s) | Splash · Generation (tokens/s) | LWIE · First token (s) | Splash · First token (s) | LWIE · Whole request (s) | Splash · Whole request (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code-64` | 164.5 | 121.7 (+35.2%) | 0.088 | 0.580 (-84.7%) | 6.31 | 9.01 (-30.0%) |
| `code-256` | 198.6 | 121.3 (+63.7%) | 0.157 | 0.710 (-77.9%) | 5.30 | 9.16 (-42.1%) |
| `code-1k` | 197.6 | 121.6 (+62.5%) | 0.395 | 0.962 (-58.9%) | 5.59 | 9.36 (-40.3%) |

**New texts of 4,000 to 129,000 tokens**

| Prompt | LWIE · Generation (tokens/s) | Splash · Generation (tokens/s) | LWIE · First token (s) | Splash · First token (s) | LWIE · Whole request (s) | Splash · Whole request (s) | LWIE · Peak of the process (GB) | Splash · Peak of the process (GB) | LWIE · Wired memory of the Mac (GB) | Splash · Wired memory of the Mac (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code-4k` | 187.2 | 127.9 (+46.4%) | 1.35 | 1.50 (-10.1%) | 6.82 | 9.46 (-28.0%) | 18.86 | 18.49 (+2.0%) | 18.55 | 17.54 (+5.7%) |
| `code-32k` | 152.5 | 111.8 (+36.4%) | 10.77 | 11.89 (-9.4%) | 17.50 | 21.00 (-16.6%) | 19.12 | 18.47 (+3.5%) | 18.80 | 17.57 (+7.0%) |
| `code-100k` | 141.2 | 107.6 (+31.3%) | 34.83 | 37.09 (-6.1%) | 42.14 | 46.65 (-9.7%) | 19.25 | 18.94 (+1.6%) | 18.94 | 18.06 (+4.9%) |
| `code-129k` | 146.2 | 111.8 (+30.7%) | 45.44 | 48.28 (-5.9%) | 52.56 | 57.25 (-8.2%) | 19.24 | 19.34 (-0.5%) | 19.04 | 18.43 (+3.3%) |

**Second turn of a conversation**

| Prompt | LWIE · First token (s) | Splash · First token (s) |
| --- | ---: | ---: |
| `code-4k` | 0.076 | 0.228 (-66.7%) |
| `code-32k` | 0.078 | 0.252 (-68.9%) |

**Replies that repeat the request, temperature 1.0**

| Prompt | LWIE · Generation (tokens/s) | Splash · Generation (tokens/s) | LWIE · First token (s) | Splash · First token (s) | LWIE · Whole request (s) | Splash · Whole request (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `edit` | 443.7 | 197.0 (+125.3%) | 0.307 | 0.904 (-66.0%) | 1.68 | 3.98 (-57.7%) |
| `edit-long` | 473.8 | 194.6 (+143.4%) | 0.419 | 1.01 (-58.5%) | 2.58 | 6.26 (-58.8%) |
| `edit-prose` | 420.1 | 217.5 (+93.1%) | 0.217 | 0.816 (-73.5%) | 1.24 | 2.78 (-55.4%) |

**Replies that repeat the request, temperature 0**

| Prompt | LWIE · Generation (tokens/s) | Splash · Generation (tokens/s) | LWIE · First token (s) | Splash · First token (s) | LWIE · Whole request (s) | Splash · Whole request (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `edit` | 468.2 | 201.4 (+132.4%) | 0.279 | 0.876 (-68.2%) | 1.57 | 3.88 (-59.6%) |
| `edit-long` | 470.5 | 197.9 (+137.8%) | 0.410 | 0.967 (-57.6%) | 2.59 | 6.14 (-57.9%) |
| `edit-prose` | 421.4 | 223.4 (+88.6%) | 0.216 | 0.792 (-72.8%) | 1.24 | 2.73 (-54.7%) |

## Points where LWIE does not lead

Speed: none of 221 comparisons of this report, by the median.

Memory is reported as measured. LWIE sets aside the memory of its whole context at the start, so it uses more than an engine whose memory grows with the prompt on short prompts. The tables above have every value.

## Every chart of the three comparisons

### Beside llama.cpp

From the [report](../omnicoder-m5-pro-v6/report.md) of LWIE 0.59.18-beta, with that version of LWIE in every chart.

**Figure 11. Generation mtp on**

![Generation mtp on](../omnicoder-m5-pro-v6/data/results/figures/generation-mtp-on.png)

**Figure 12. Generation**

![Generation](../omnicoder-m5-pro-v6/data/results/figures/generation.png)

**Figure 13. Memory prompt**

![Memory prompt](../omnicoder-m5-pro-v6/data/results/figures/memory-prompt.png)

**Figure 14. Memory reply**

![Memory reply](../omnicoder-m5-pro-v6/data/results/figures/memory-reply.png)

**Figure 15. Pair generation**

![Pair generation](../omnicoder-m5-pro-v6/data/results/figures/pair-generation.png)

**Figure 16. Pair prefill**

![Pair prefill](../omnicoder-m5-pro-v6/data/results/figures/pair-prefill.png)

**Figure 17. Prefill**

![Prefill](../omnicoder-m5-pro-v6/data/results/figures/prefill.png)

**Figure 18. Prose generation**

![Prose generation](../omnicoder-m5-pro-v6/data/results/figures/prose-generation.png)

**Figure 19. Prose throughput**

![Prose throughput](../omnicoder-m5-pro-v6/data/results/figures/prose-throughput.png)

**Figure 20. Several generation**

![Several generation](../omnicoder-m5-pro-v6/data/results/figures/several-generation.png)

**Figure 21. Several memory prompt**

![Several memory prompt](../omnicoder-m5-pro-v6/data/results/figures/several-memory-prompt.png)

**Figure 22. Several memory**

![Several memory](../omnicoder-m5-pro-v6/data/results/figures/several-memory.png)

**Figure 23. Several throughput**

![Several throughput](../omnicoder-m5-pro-v6/data/results/figures/several-throughput.png)

**Figure 24. Speedup mtp on**

![Speedup mtp on](../omnicoder-m5-pro-v6/data/results/figures/speedup-mtp-on.png)

**Figure 25. Speedup**

![Speedup](../omnicoder-m5-pro-v6/data/results/figures/speedup.png)

**Figure 26. Texts generation**

![Texts generation](../omnicoder-m5-pro-v6/data/results/figures/texts-generation.png)

**Figure 27. Throughput**

![Throughput](../omnicoder-m5-pro-v6/data/results/figures/throughput.png)

### Beside oMLX

From the [report](../omnicoder-omlx-m5-pro/report.md) of LWIE 0.59.18-beta.

**Figure 28. First token**

![First token](../omnicoder-omlx-m5-pro/data/results/figures/first-token.png)

**Figure 29. Generation mtp on**

![Generation mtp on](../omnicoder-omlx-m5-pro/data/results/figures/generation-mtp-on.png)

**Figure 30. Generation**

![Generation](../omnicoder-omlx-m5-pro/data/results/figures/generation.png)

**Figure 31. Memory prompt**

![Memory prompt](../omnicoder-omlx-m5-pro/data/results/figures/memory-prompt.png)

**Figure 32. Memory reply**

![Memory reply](../omnicoder-omlx-m5-pro/data/results/figures/memory-reply.png)

**Figure 33. Request mtp on**

![Request mtp on](../omnicoder-omlx-m5-pro/data/results/figures/request-mtp-on.png)

**Figure 34. Request**

![Request](../omnicoder-omlx-m5-pro/data/results/figures/request.png)

**Figure 35. Speedup**

![Speedup](../omnicoder-omlx-m5-pro/data/results/figures/speedup.png)

**Figure 36. Texts generation**

![Texts generation](../omnicoder-omlx-m5-pro/data/results/figures/texts-generation.png)

### Beside Splash

From the [report](../qwen4-beside-splash-v2/report.md) of Qwen4.

**Figure 37. First token edit greedy**

![First token edit greedy](../qwen4-beside-splash-v2/charts/first-token-edit-greedy.png)

**Figure 38. First token edit sampled**

![First token edit sampled](../qwen4-beside-splash-v2/charts/first-token-edit-sampled.png)

**Figure 39. First token length long**

![First token length long](../qwen4-beside-splash-v2/charts/first-token-length-long.png)

**Figure 40. First token length short**

![First token length short](../qwen4-beside-splash-v2/charts/first-token-length-short.png)

**Figure 41. First token second turn**

![First token second turn](../qwen4-beside-splash-v2/charts/first-token-second-turn.png)

**Figure 42. First token short greedy**

![First token short greedy](../qwen4-beside-splash-v2/charts/first-token-short-greedy.png)

**Figure 43. First token short sampled**

![First token short sampled](../qwen4-beside-splash-v2/charts/first-token-short-sampled.png)

**Figure 44. Generation edit greedy**

![Generation edit greedy](../qwen4-beside-splash-v2/charts/generation-edit-greedy.png)

**Figure 45. Generation edit sampled**

![Generation edit sampled](../qwen4-beside-splash-v2/charts/generation-edit-sampled.png)

**Figure 46. Generation length long**

![Generation length long](../qwen4-beside-splash-v2/charts/generation-length-long.png)

**Figure 47. Generation length short**

![Generation length short](../qwen4-beside-splash-v2/charts/generation-length-short.png)

**Figure 48. Generation short greedy**

![Generation short greedy](../qwen4-beside-splash-v2/charts/generation-short-greedy.png)

**Figure 49. Generation short sampled**

![Generation short sampled](../qwen4-beside-splash-v2/charts/generation-short-sampled.png)

**Figure 50. Memory length long**

![Memory length long](../qwen4-beside-splash-v2/charts/memory-length-long.png)

**Figure 51. Memory short sampled**

![Memory short sampled](../qwen4-beside-splash-v2/charts/memory-short-sampled.png)

**Figure 52. Request edit greedy**

![Request edit greedy](../qwen4-beside-splash-v2/charts/request-edit-greedy.png)

**Figure 53. Request edit sampled**

![Request edit sampled](../qwen4-beside-splash-v2/charts/request-edit-sampled.png)

**Figure 54. Request length long**

![Request length long](../qwen4-beside-splash-v2/charts/request-length-long.png)

**Figure 55. Request length short**

![Request length short](../qwen4-beside-splash-v2/charts/request-length-short.png)

**Figure 56. Request short greedy**

![Request short greedy](../qwen4-beside-splash-v2/charts/request-short-greedy.png)

**Figure 57. Request short sampled**

![Request short sampled](../qwen4-beside-splash-v2/charts/request-short-sampled.png)

**Figure 58. Wired length long**

![Wired length long](../qwen4-beside-splash-v2/charts/wired-length-long.png)

**Figure 59. Wired short sampled**

![Wired short sampled](../qwen4-beside-splash-v2/charts/wired-short-sampled.png)

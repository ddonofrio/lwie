# LWIE beside llama.cpp, oMLX and Splash

Four inference engines on one Mac mini with Apple M5 Pro and 24 GiB, macOS 27.2.1: LWIE, [llama.cpp](https://github.com/ggml-org/llama.cpp), [oMLX](https://github.com/jundot/omlx) and Splash. This report joins the values of the three closed comparisons of LWIE with each of them. It measures nothing itself.

[Method](method.md) · [How to rebuild it](README.md#rebuild)

**The engines ran different models.** llama.cpp and oMLX ran OmniCoder-9B in 8 bits, a model of the Qwen3.5 family. Splash ran Qwen4-35B-A3B. LWIE ran both. The charts of the four engines show each engine once, with its drafts on and with the model named beside it: llama.cpp and oMLX with OmniCoder-9B, and Splash and LWIE with Qwen4-35B-A3B. So in those charts LWIE and Splash share a model, and the distance from LWIE to llama.cpp and oMLX joins the engine and the model. The [tables](#qwen35-in-numbers-lwie-llamacpp-and-omlx) and the [charts of each comparison](#every-chart-of-the-three-comparisons) have LWIE beside llama.cpp and oMLX on OmniCoder-9B itself.

| Engine | Version | Model and weights | Drafts | Source of its values |
| --- | --- | --- | --- | --- |
| LWIE on Qwen3.5 | 0.59.18-beta | OmniCoder-9B, GGUF Q8_0 | Adaptive MTP, its default | [Comparison with oMLX](../omnicoder-omlx-m5-pro/report.md) |
| llama.cpp | `7b923e60` | OmniCoder-9B, GGUF Q8_0 | MTP with 4 drafts | [Comparison with llama.cpp](../omnicoder-m5-pro-v5/report.md), 2 rounds |
| oMLX | 0.8.10.dev1 | OmniCoder-9B, MLX 8 bits | Its own adaptive MTP | [Comparison with oMLX](../omnicoder-omlx-m5-pro/report.md), 2 to 5 rounds |
| Splash | 1.9.1 | Qwen4-35B-A3B, UD-IQ4_XS | The draft of its own launch | [Comparison with Splash](../qwen4-beside-splash-v2/report.md), 8 replies in 4 processes |
| LWIE on Qwen4 | 0.59.3-beta | Qwen4-35B-A3B, UD-IQ4_XS | DFlash2 | The same. [Its values stand for 0.59.18-beta](../qwen4-beside-splash-v2/report.md) |

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. Every reply has 1,024 tokens, and each engine answers one request at a time. The fan is at its maximum for every engine. Each value is the median of its rounds or replies, and its line joins the lowest and the highest.

In the tables LWIE on Qwen3.5 has its newest values, those of 0.59.18-beta. llama.cpp was measured beside LWIE 0.59.3-beta, and its values are those of that series. The [method](method.md#one-value-of-lwie-on-qwen35) states what differs between the two series.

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

The three engines that ran OmniCoder-9B, LWIE among them, with MTP. The memory is the wired memory of the Mac above its level before the process. LWIE sets aside the memory of a context of 131,072 tokens for a prompt of any length, and oMLX's grows with the prompt. On Qwen4 the Splash study reads the peak of the process and the wired memory of the whole Mac, which are other quantities, so they are in the [tables](#qwen4-lwie-and-splash) alone.

**Figure 9. Memory while the prompt is read, peak**

![Memory while the prompt is read, peak](figures/engines-memory-prompt-by-length.png)

[CSV](figures/engines-memory-prompt-by-length.csv) · [SVG](figures/engines-memory-prompt-by-length.svg)

**Figure 10. Memory while the reply is written, peak**

![Memory while the reply is written, peak](figures/engines-memory-reply-by-length.png)

[CSV](figures/engines-memory-reply-by-length.csv) · [SVG](figures/engines-memory-reply-by-length.svg)

## Qwen3.5 in numbers: LWIE, llama.cpp and oMLX

OmniCoder-9B in 8 bits. The percentage beside a rival is the change of LWIE against it. LWIE is 0.59.18-beta. Each value of oMLX is the better one of its two memory limits.

**Generation speed (tokens/s). Without drafts**

| Prompt | LWIE | llama.cpp | oMLX |
| --- | ---: | ---: | ---: |
| 10K | 31.81 | 30.61 (+3.9%) | 31.23 (+1.9%) |
| 20K | 30.60 | 29.27 (+4.5%) | 30.04 (+1.9%) |
| 30K | 29.45 | 28.01 (+5.1%) | 29.12 (+1.1%) |
| 40K | 28.33 | 26.75 (+5.9%) | 28.12 (+0.8%) |
| 50K | 27.35 | 25.67 (+6.5%) | 27.07 (+1.0%) |
| 60K | 26.42 | 24.54 (+7.6%) | 26.21 (+0.8%) |
| 70K | 25.53 | 23.58 (+8.3%) | 25.28 (+1.0%) |
| 80K | 24.69 | 22.59 (+9.3%) | 24.37 (+1.3%) |
| 90K | 23.89 | 21.74 (+9.9%) | 23.53 (+1.5%) |
| 100K | 23.06 | 20.85 (+10.6%) | 22.69 (+1.6%) |
| 110K | 22.48 | 20.02 (+12.3%) | 21.88 (+2.8%) |
| 125K | 21.51 | 18.89 (+13.8%) | 20.68 (+4.0%) |

**Generation speed (tokens/s). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts | oMLX · adaptive MTP |
| --- | ---: | ---: | ---: |
| 10K | 131.4 | 78.83 (+66.6%) | 97.24 (+35.1%) |
| 20K | 127.8 | 72.91 (+75.3%) | 88.92 (+43.7%) |
| 30K | 123.2 | 67.63 (+82.1%) | 80.93 (+52.2%) |
| 40K | 120.4 | 63.06 (+91.0%) | 73.13 (+64.7%) |
| 50K | 117.5 | 59.07 (+98.9%) | 67.89 (+73.1%) |
| 60K | 114.4 | 55.32 (+106.8%) | 63.19 (+81.1%) |
| 70K | 112.3 | 52.24 (+115.0%) | 58.55 (+91.8%) |
| 80K | 107.8 | 49.23 (+119.0%) | 54.77 (+96.9%) |
| 90K | 106.4 | 46.62 (+128.3%) | 51.71 (+105.8%) |
| 100K | 104.4 | 44.31 (+135.7%) | 49.11 (+112.7%) |
| 110K | 103.5 | 42.09 (+145.8%) | 46.46 (+122.7%) |
| 125K | 99.45 | 39.16 (+154.0%) | 41.94 (+137.2%) |
| 10K prose | 51.21 | 40.41 (+26.7%) | 51.18 (+0.1%) |
| 10K conversation | 50.91 | 37.44 (+36.0%) | 50.27 (+1.3%) |

**Time to first token (s). Without drafts**

| Prompt | LWIE | llama.cpp | oMLX |
| --- | ---: | ---: | ---: |
| 10K | 6.06 | 9.48 (-36.1%) | 6.33 (-4.3%) |
| 20K | 12.52 | 20.43 (-38.7%) | 13.27 (-5.7%) |
| 30K | 19.62 | 32.92 (-40.4%) | 20.89 (-6.1%) |
| 40K | 27.39 | 47.04 (-41.8%) | 29.29 (-6.5%) |
| 50K | 35.71 | 62.87 (-43.2%) | 38.40 (-7.0%) |
| 60K | 44.88 | 80.39 (-44.2%) | 48.25 (-7.0%) |
| 70K | 54.36 | 99.67 (-45.5%) | 58.84 (-7.6%) |
| 80K | 64.61 | 120.5 (-46.4%) | 70.13 (-7.9%) |
| 90K | 75.59 | 143.3 (-47.2%) | 82.28 (-8.1%) |
| 100K | 87.37 | 167.4 (-47.8%) | 95.08 (-8.1%) |
| 110K | 99.65 | 193.3 (-48.4%) | 108.6 (-8.3%) |
| 125K | 121.1 | 235.4 (-48.6%) | 130.4 (-7.1%) |

**Time to first token (s). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts | oMLX · adaptive MTP |
| --- | ---: | ---: | ---: |
| 10K | 6.05 | 10.36 (-41.7%) | 6.56 (-7.9%) |
| 20K | 12.53 | 22.36 (-43.9%) | 13.86 (-9.6%) |
| 30K | 19.64 | 36.06 (-45.6%) | 21.93 (-10.5%) |
| 40K | 27.40 | 51.62 (-46.9%) | 30.92 (-11.4%) |
| 50K | 35.72 | 69.08 (-48.3%) | 40.75 (-12.3%) |
| 60K | 44.89 | 88.47 (-49.3%) | 51.38 (-12.6%) |
| 70K | 54.41 | 109.7 (-50.4%) | 62.84 (-13.4%) |
| 80K | 64.65 | 132.8 (-51.3%) | 75.10 (-13.9%) |
| 90K | 75.59 | 157.9 (-52.1%) | 88.22 (-14.3%) |
| 100K | 87.36 | 184.8 (-52.7%) | 102.3 (-14.6%) |
| 110K | 99.80 | 213.6 (-53.3%) | 117.3 (-14.9%) |
| 125K | 121.3 | 260.5 (-53.5%) | 141.2 (-14.1%) |
| 10K prose | 6.04 | 10.38 (-41.8%) | 6.56 (-7.9%) |
| 10K conversation | 6.04 | 10.37 (-41.8%) | 6.56 (-7.9%) |

**Whole request (s). Without drafts**

| Prompt | LWIE | llama.cpp | oMLX |
| --- | ---: | ---: | ---: |
| 10K | 38.22 | 42.90 (-10.9%) | 39.08 (-2.2%) |
| 20K | 45.96 | 55.38 (-17.0%) | 47.33 (-2.9%) |
| 30K | 54.35 | 69.44 (-21.7%) | 56.02 (-3.0%) |
| 40K | 63.50 | 85.29 (-25.6%) | 65.67 (-3.3%) |
| 50K | 73.12 | 102.7 (-28.8%) | 76.19 (-4.0%) |
| 60K | 83.60 | 122.1 (-31.5%) | 87.28 (-4.2%) |
| 70K | 94.43 | 143.0 (-34.0%) | 99.32 (-4.9%) |
| 80K | 106.0 | 165.8 (-36.0%) | 112.1 (-5.4%) |
| 90K | 118.4 | 190.4 (-37.8%) | 125.8 (-5.8%) |
| 100K | 131.7 | 216.5 (-39.1%) | 140.2 (-6.0%) |
| 110K | 145.2 | 244.4 (-40.6%) | 155.4 (-6.6%) |
| 125K | 168.7 | 289.6 (-41.8%) | 179.9 (-6.3%) |

**Whole request (s). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts | oMLX · adaptive MTP |
| --- | ---: | ---: | ---: |
| 10K | 13.83 | 23.34 (-40.7%) | 17.09 (-19.1%) |
| 20K | 20.54 | 36.39 (-43.6%) | 25.37 (-19.1%) |
| 30K | 27.94 | 51.19 (-45.4%) | 34.57 (-19.2%) |
| 40K | 35.90 | 67.84 (-47.1%) | 44.91 (-20.1%) |
| 50K | 44.43 | 86.40 (-48.6%) | 55.83 (-20.4%) |
| 60K | 53.83 | 107.0 (-49.7%) | 67.63 (-20.4%) |
| 70K | 63.52 | 129.3 (-50.9%) | 80.73 (-21.3%) |
| 80K | 74.13 | 153.6 (-51.7%) | 93.78 (-20.9%) |
| 90K | 85.20 | 179.8 (-52.6%) | 108.0 (-21.1%) |
| 100K | 97.16 | 207.9 (-53.3%) | 123.2 (-21.1%) |
| 110K | 109.7 | 237.9 (-53.9%) | 139.3 (-21.2%) |
| 125K | 131.5 | 286.6 (-54.1%) | 165.6 (-20.6%) |
| 10K prose | 26.01 | 35.69 (-27.1%) | 26.55 (-2.0%) |
| 10K conversation | 26.13 | 37.70 (-30.7%) | 26.91 (-2.9%) |

**Memory while the prompt is read, peak (GiB). Without drafts**

| Prompt | LWIE | llama.cpp | oMLX |
| --- | ---: | ---: | ---: |
| 10K | 12.42 | 12.63 (-1.7%) | 10.90 (+14.0%) |
| 20K | 12.48 | 12.71 (-1.8%) | 11.21 (+11.3%) |
| 30K | 12.50 | 12.71 (-1.7%) | 11.52 (+8.5%) |
| 40K | 12.50 | 12.72 (-1.8%) | 11.85 (+5.4%) |
| 50K | 12.55 | 12.72 (-1.4%) | 12.13 (+3.5%) |
| 60K | 12.54 | 12.74 (-1.6%) | 12.45 (+0.7%) |
| 70K | 12.53 | 12.74 (-1.6%) | 12.76 (-1.8%) |
| 80K | 12.54 | 12.72 (-1.4%) | 13.15 (-4.6%) |
| 90K | 12.49 | 12.74 (-2.0%) | 13.09 (-4.6%) |
| 100K | 12.73 | 12.74 (-0.1%) | 13.13 (-3.1%) |
| 110K | 12.62 | 12.69 (-0.6%) | 13.51 (-6.6%) |
| 125K | 12.62 | 12.74 (-0.9%) | 13.87 (-9.0%) |

**Memory while the prompt is read, peak (GiB). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts | oMLX · adaptive MTP |
| --- | ---: | ---: | ---: |
| 10K | 13.34 | 13.74 (-2.9%) | 11.61 (+14.8%) |
| 20K | 13.42 | 13.79 (-2.7%) | 11.92 (+12.6%) |
| 30K | 13.35 | 13.81 (-3.3%) | 12.31 (+8.4%) |
| 40K | 13.43 | 13.84 (-3.0%) | 12.75 (+5.3%) |
| 50K | 13.40 | 13.90 (-3.6%) | 13.10 (+2.3%) |
| 60K | 13.43 | 13.87 (-3.2%) | 13.30 (+1.0%) |
| 70K | 13.42 | 13.86 (-3.1%) | 13.48 (-0.5%) |
| 80K | 13.44 | 13.84 (-2.9%) | 13.60 (-1.2%) |
| 90K | 13.44 | 13.82 (-2.8%) | 13.84 (-2.9%) |
| 100K | 13.43 | 13.85 (-3.1%) | 13.86 (-3.2%) |
| 110K | 13.49 | 13.91 (-3.1%) | 13.63 (-1.0%) |
| 125K | 13.56 | 13.84 (-2.0%) | 15.99 (-15.2%) |
| 10K prose | 13.32 | 13.83 (-3.7%) | 11.59 (+15.0%) |
| 10K conversation | 13.41 | 13.74 (-2.4%) | 11.61 (+15.5%) |

**Memory while the reply is written, peak (GiB). Without drafts**

| Prompt | LWIE | llama.cpp | oMLX |
| --- | ---: | ---: | ---: |
| 10K | 12.51 | 12.72 (-1.7%) | 10.17 (+23.0%) |
| 20K | 12.47 | 12.68 (-1.7%) | 11.13 (+12.0%) |
| 30K | 12.46 | 12.70 (-1.9%) | 11.72 (+6.3%) |
| 40K | 12.50 | 12.73 (-1.8%) | 13.05 (-4.2%) |
| 50K | 12.51 | 12.73 (-1.7%) | 12.27 (+1.9%) |
| 60K | 12.50 | 12.74 (-1.9%) | 11.93 (+4.8%) |
| 70K | 12.51 | 12.71 (-1.6%) | 11.50 (+8.8%) |
| 80K | 12.52 | 12.72 (-1.5%) | 11.85 (+5.7%) |
| 90K | 12.47 | 12.74 (-2.1%) | 12.19 (+2.3%) |
| 100K | 12.66 | 12.74 (-0.6%) | 12.60 (+0.5%) |
| 110K | 12.53 | 12.70 (-1.4%) | 12.94 (-3.2%) |
| 125K | 12.50 | 12.74 (-1.8%) | 13.45 (-7.0%) |

**Memory while the reply is written, peak (GiB). With drafts**

| Prompt | LWIE · adaptive MTP | llama.cpp · MTP, 4 drafts | oMLX · adaptive MTP |
| --- | ---: | ---: | ---: |
| 10K | 13.29 | 13.78 (-3.5%) | 11.07 (+20.1%) |
| 20K | 13.34 | 13.79 (-3.3%) | 12.09 (+10.4%) |
| 30K | 13.30 | 13.79 (-3.6%) | 13.17 (+1.0%) |
| 40K | 13.30 | 13.84 (-3.9%) | 14.32 (-7.1%) |
| 50K | 13.37 | 13.87 (-3.6%) | 13.71 (-2.5%) |
| 60K | 13.35 | 13.80 (-3.3%) | 13.17 (+1.4%) |
| 70K | 13.30 | 13.79 (-3.6%) | 13.13 (+1.3%) |
| 80K | 13.30 | 13.79 (-3.6%) | 13.66 (-2.6%) |
| 90K | 13.31 | 13.82 (-3.7%) | 14.11 (-5.7%) |
| 100K | 13.30 | 13.79 (-3.6%) | 14.56 (-8.7%) |
| 110K | 13.32 | 13.94 (-4.5%) | 14.18 (-6.1%) |
| 125K | 13.34 | 13.85 (-3.7%) | 15.67 (-14.9%) |
| 10K prose | 13.30 | 13.74 (-3.2%) | 10.92 (+21.8%) |
| 10K conversation | 13.41 | 13.84 (-3.1%) | 10.92 (+22.8%) |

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

From the [report](../omnicoder-m5-pro-v5/report.md) of LWIE 0.59.3-beta, with that version of LWIE in every chart.

**Figure 11. Acceptance**

![Acceptance](../omnicoder-m5-pro-v5/data/results/figures/acceptance.png)

**Figure 12. Generation mtp on**

![Generation mtp on](../omnicoder-m5-pro-v5/data/results/figures/generation-mtp-on.png)

**Figure 13. Generation**

![Generation](../omnicoder-m5-pro-v5/data/results/figures/generation.png)

**Figure 14. Memory prompt**

![Memory prompt](../omnicoder-m5-pro-v5/data/results/figures/memory-prompt.png)

**Figure 15. Memory reply**

![Memory reply](../omnicoder-m5-pro-v5/data/results/figures/memory-reply.png)

**Figure 16. Pair generation**

![Pair generation](../omnicoder-m5-pro-v5/data/results/figures/pair-generation.png)

**Figure 17. Pair prefill**

![Pair prefill](../omnicoder-m5-pro-v5/data/results/figures/pair-prefill.png)

**Figure 18. Prefill mtp off**

![Prefill mtp off](../omnicoder-m5-pro-v5/data/results/figures/prefill-mtp-off.png)

**Figure 19. Prefill**

![Prefill](../omnicoder-m5-pro-v5/data/results/figures/prefill.png)

**Figure 20. Prose generation**

![Prose generation](../omnicoder-m5-pro-v5/data/results/figures/prose-generation.png)

**Figure 21. Prose throughput**

![Prose throughput](../omnicoder-m5-pro-v5/data/results/figures/prose-throughput.png)

**Figure 22. Several generation**

![Several generation](../omnicoder-m5-pro-v5/data/results/figures/several-generation.png)

**Figure 23. Several memory**

![Several memory](../omnicoder-m5-pro-v5/data/results/figures/several-memory.png)

**Figure 24. Several throughput**

![Several throughput](../omnicoder-m5-pro-v5/data/results/figures/several-throughput.png)

**Figure 25. Speedup mtp off**

![Speedup mtp off](../omnicoder-m5-pro-v5/data/results/figures/speedup-mtp-off.png)

**Figure 26. Speedup mtp on**

![Speedup mtp on](../omnicoder-m5-pro-v5/data/results/figures/speedup-mtp-on.png)

**Figure 27. Speedup**

![Speedup](../omnicoder-m5-pro-v5/data/results/figures/speedup.png)

**Figure 28. Texts generation**

![Texts generation](../omnicoder-m5-pro-v5/data/results/figures/texts-generation.png)

**Figure 29. Throughput**

![Throughput](../omnicoder-m5-pro-v5/data/results/figures/throughput.png)

### Beside oMLX

From the [report](../omnicoder-omlx-m5-pro/report.md) of LWIE 0.59.18-beta.

**Figure 30. First token**

![First token](../omnicoder-omlx-m5-pro/data/results/figures/first-token.png)

**Figure 31. Generation mtp on**

![Generation mtp on](../omnicoder-omlx-m5-pro/data/results/figures/generation-mtp-on.png)

**Figure 32. Generation**

![Generation](../omnicoder-omlx-m5-pro/data/results/figures/generation.png)

**Figure 33. Memory prompt**

![Memory prompt](../omnicoder-omlx-m5-pro/data/results/figures/memory-prompt.png)

**Figure 34. Memory reply**

![Memory reply](../omnicoder-omlx-m5-pro/data/results/figures/memory-reply.png)

**Figure 35. Request mtp on**

![Request mtp on](../omnicoder-omlx-m5-pro/data/results/figures/request-mtp-on.png)

**Figure 36. Request**

![Request](../omnicoder-omlx-m5-pro/data/results/figures/request.png)

**Figure 37. Speedup**

![Speedup](../omnicoder-omlx-m5-pro/data/results/figures/speedup.png)

**Figure 38. Texts generation**

![Texts generation](../omnicoder-omlx-m5-pro/data/results/figures/texts-generation.png)

### Beside Splash

From the [report](../qwen4-beside-splash-v2/report.md) of Qwen4.

**Figure 39. First token edit greedy**

![First token edit greedy](../qwen4-beside-splash-v2/charts/first-token-edit-greedy.png)

**Figure 40. First token edit sampled**

![First token edit sampled](../qwen4-beside-splash-v2/charts/first-token-edit-sampled.png)

**Figure 41. First token length long**

![First token length long](../qwen4-beside-splash-v2/charts/first-token-length-long.png)

**Figure 42. First token length short**

![First token length short](../qwen4-beside-splash-v2/charts/first-token-length-short.png)

**Figure 43. First token second turn**

![First token second turn](../qwen4-beside-splash-v2/charts/first-token-second-turn.png)

**Figure 44. First token short greedy**

![First token short greedy](../qwen4-beside-splash-v2/charts/first-token-short-greedy.png)

**Figure 45. First token short sampled**

![First token short sampled](../qwen4-beside-splash-v2/charts/first-token-short-sampled.png)

**Figure 46. Generation edit greedy**

![Generation edit greedy](../qwen4-beside-splash-v2/charts/generation-edit-greedy.png)

**Figure 47. Generation edit sampled**

![Generation edit sampled](../qwen4-beside-splash-v2/charts/generation-edit-sampled.png)

**Figure 48. Generation length long**

![Generation length long](../qwen4-beside-splash-v2/charts/generation-length-long.png)

**Figure 49. Generation length short**

![Generation length short](../qwen4-beside-splash-v2/charts/generation-length-short.png)

**Figure 50. Generation short greedy**

![Generation short greedy](../qwen4-beside-splash-v2/charts/generation-short-greedy.png)

**Figure 51. Generation short sampled**

![Generation short sampled](../qwen4-beside-splash-v2/charts/generation-short-sampled.png)

**Figure 52. Memory length long**

![Memory length long](../qwen4-beside-splash-v2/charts/memory-length-long.png)

**Figure 53. Memory short sampled**

![Memory short sampled](../qwen4-beside-splash-v2/charts/memory-short-sampled.png)

**Figure 54. Request edit greedy**

![Request edit greedy](../qwen4-beside-splash-v2/charts/request-edit-greedy.png)

**Figure 55. Request edit sampled**

![Request edit sampled](../qwen4-beside-splash-v2/charts/request-edit-sampled.png)

**Figure 56. Request length long**

![Request length long](../qwen4-beside-splash-v2/charts/request-length-long.png)

**Figure 57. Request length short**

![Request length short](../qwen4-beside-splash-v2/charts/request-length-short.png)

**Figure 58. Request short greedy**

![Request short greedy](../qwen4-beside-splash-v2/charts/request-short-greedy.png)

**Figure 59. Request short sampled**

![Request short sampled](../qwen4-beside-splash-v2/charts/request-short-sampled.png)

**Figure 60. Wired length long**

![Wired length long](../qwen4-beside-splash-v2/charts/wired-length-long.png)

**Figure 61. Wired short sampled**

![Wired short sampled](../qwen4-beside-splash-v2/charts/wired-short-sampled.png)

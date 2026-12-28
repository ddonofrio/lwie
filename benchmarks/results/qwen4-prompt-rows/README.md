# New prompts of Qwen4-35B-A3B and their rows on the SSD

Measured on 28 December 2026 for [issue #201](https://github.com/ddonofrio/lwie/issues/201), on the Mac mini with M5 Pro and 24 GiB, High Power and the fan at its maximum. The engine alone, at d0d1733e.

**A text that was not read before gives its first token 9.1% sooner at 1,000 tokens and 6.0% sooner at 4,000.** A text read before gives it 2.4% sooner at 1,000, and shows no difference at 4,000.

First token in ms, median of eight visits in four processes, lowest and highest in brackets:

| Tokens | Before | Three blocks ahead | Six, the default | Before, rows cached | Default, rows cached |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 433.6 (432.3 to 435.6) | 394.5 (393.0 to 395.5) | **394.0 (392.9 to 395.1)** | 367.8 (367.0 to 371.3) | 358.9 (358.6 to 359.7) |
| 4,000 | 1,458.9 (1,456.0 to 1,461.8) | 1,387.0 (1,385.5 to 1,389.6) | **1,371.4 (1,369.0 to 1,374.2)** | 1,330.9 (1,328.1 to 1,338.6) | 1,326.3 (1,324.2 to 1,336.1) |

[turn.sh](turn.sh) repeats it, and [QWEN4-88](../../../.agents/investigations/qwen4-88.md) explains the forms and those that lost.

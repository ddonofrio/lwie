# Long conversations in LWIE and Splash on Qwen4

**With new text LWIE generates faster than Splash at 100,000 and at 129,000 tokens.** [The series before](../qwen4-beside-splash/report.md) had four replies a point there, and its ranges overlapped.

Tokens a second, the median of the replies, and in parentheses the lowest and the highest median of a process.

| Replies counted | Tokens before the reply | LWIE | Splash | Result |
| --- | --- | ---: | ---: | --- |
| New text | 101,000 to 103,000 | 172.6 (157.3 to 189.1), 9 | 124.9 (121.8 to 136.7), 12 | LWIE faster |
| New text | 126,000 to 129,000 | 166.2 (157.6 to 174.6), 14 | 122.2 (112.1 to 142.9), 10 | LWIE faster |
| All after the first one | 101,000 to 103,000 | 184.3 (168.6 to 189.1), 11 | 124.9 (121.8 to 136.7), 12 | LWIE faster |
| All after the first one | 126,000 to 129,000 | 166.2 (157.6 to 174.6), 14 | 134.9 (112.1 to 165.1), 16 | level |

- **The rule.** An engine is faster only if the lowest median of its processes is above the highest of the other's. This and "all after the first one" were fixed before the run.
- **New text.** At temperature 0 some replies repeat earlier ones of their conversation, and a draft guesses such text almost whole. So half or more of a reply's runs of 12 words must not occur before. This limit was fixed after the first process of each engine, before the other six. It leaves out six replies of Splash at 129,000 tokens and the two fastest of LWIE at 100,000, 381.7 and 407.4 tokens/s.
- **First token at 100,004 tokens**, read whole: 35.21 to 35.27 s in LWIE and 37.48 to 37.57 in Splash, four each. The series before had them level.
- **One fault in LWIE.** At the fifth turn, where a message adds 22,000 tokens, `lwie-1` read its whole prompt again: 44.67 s to the first token, against 8.26 to 8.29 in the other three and 8.87 to 8.94 in Splash. [QWEN4-46](../../../.agents/investigations/qwen4-46.md) has the cause that the code shows, the repair, and its times on a shorter conversation.

## How it ran

LWIE 0.58.20-alpha at `47356e38`, the files of `main` at `09458bcf`, and Splash 1.9.1, each with its default settings, on a Mac mini with M5 Pro and 24 GB, on 28 December 2026. Eight processes in the order S L L S S L L S, 16.4 minutes. A process reads one prompt of 100,004 tokens of code and goes on by turns, so one reading gives eight replies of up to 1,024 tokens at temperature 0. The fifth message brings the text to about 126,000 tokens. A reply counts with 512 tokens or more, and the first one of a process stands apart.

[The testbed](../../steady.md) accepted all 64 replies, every one at 1,620 MHz. Swap grew by 3.3 MB, between two processes. The highest footprint was 19.29 GB in LWIE and 19.54 in Splash, whose log named 6,614 slots in all four processes.

These are mostly follow-up turns, so the rates do not replace those of the series before.

[Every reply](replies.tsv), with the share of its text that `repeated` · [The program](beside.py), started by [turn.sh](turn.sh)

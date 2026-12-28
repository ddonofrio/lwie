# Go on from a Qwen4 reply that comes back as other tokens

A second turn read the last reply again in one of two visits after a prompt of 4,000 tokens, with 0.49 s to its first token in place of 0.11. A client sends the reply back as text. The model can write a word in other tokens than the tokenizer gives it, and the reuse compared token IDs only, so the prompt went back to the copy before the reply.

The recorded replies of the comparison with Splash show how often. The pieces that LWIE sent end where its tokens end. In 86 of 971 replies of 1,024 tokens, 8.9%, one of them ends inside a token of the same text tokenized again. Only places between two ASCII characters count, because LWIE holds back a part of a longer character.

A prompt whose text goes on from the held one now takes the held tokens. [The guide](../../modules/apple-m5-pro/qwen4/prefix-reuse.md#where-a-prompt-starts) has the rules. This takes no memory from the experts and changes no kernel. The tests cover control tokens, a text that differs in one byte and a reply that ends inside a character. On the Mac mini, with the case forced, a second turn went [from 0.49 s to 0.11 s at 4,000 tokens and to 0.09 s at 32,000](../../benchmarks/results/qwen4-prefix-reuse/README.md#a-reply-that-comes-back-as-other-tokens), one visit each. [QWEN4-46](../investigations/qwen4-46.md) has the history.

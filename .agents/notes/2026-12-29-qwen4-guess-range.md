# Guess in Qwen4 prompts of up to 959 tokens

A prompt from 512 tokens on read every absent expert ahead, whatever the store held. Now it waits for its routes and guesses up to 607 tokens. From 608 to 959 it begins to read ahead and stops after two blocks if they lacked few experts. On the Mac mini a new text of 520 to 850 tokens after one of the same kind (prose) gives its first token 44 to 136 ms sooner. With 400 and 500 tokens of code after prose it comes 82 and 58 ms sooner, because the choice between both ways had the constants of a pass without guesses. [QWEN4-102](../investigations/qwen4-102.md) has the measurements.

- A turn of 64 tokens after a real reply starts 11% to 16% sooner by the guesses of [QWEN4-101](../investigations/qwen4-101.md). That form was in main and is timed now.
- A turn with a seed in a long conversation guesses too. It took the options of a long prompt, which had none.

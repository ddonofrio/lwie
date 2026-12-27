# Send the first token of Qwen4 before the draft reads the prompt

The draft of [Qwen4](../../modules/apple-m5-pro/qwen4/speculation.md) reads the last 2,048 rows of a prompt, and the first token waited for that. Now `start_prompt` leaves those rows in `Unread`, the first token goes out, and the reply begins with the draft's reading. The 32 commands of that reading go to the device at once (`Draft::read_window`). The expert store takes back the memory of the rows only after it. The result has `pass_ms`, `step_ms` and `draft_window_ms`.

Validation: the draft's part took 16.6 to 17.6 ms after prompts of 4,000 and 32,000 tokens on the Mac mini. A device test checks that the guesser has read no row when the first token is known, and that the reply keeps its tokens. [QWEN4-94](../investigations/qwen4-94.md) has the figures and what they do not show.

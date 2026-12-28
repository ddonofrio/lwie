# The pass that reads a Qwen4 prompt gives its first token

The pass read all but the last token of a prompt, and a plain step then read the last one, in 16 to 24 ms. Now the last block and the head run for the last row too, inside the pass. `Options::answer` is on by default. [QWEN4-97](../investigations/qwen4-97.md) has the times: the first token comes 9 to 17 ms sooner, and the first two together 9 to 11 ms.

- The row has the bits that it has when the pass scores every row, so it rounds as the other rows of the prompt do and no longer as a plain step.
- The last block still stores the keys and values of every row first. Only the last row attends there and runs its experts.
- A text of one token, an engine of the checks with `Settings::registers`, and forms without the mixes or the attention tiles keep the step.
- The draft reads the last row from the window of the prompt.

# Go on from a Qwen4 reply that was cut inside white space

After [the match by text](2026-12-28-qwen4-same-text.md) one of twelve second turns still read the last reply again, with 0.485 s to its first token in place of about 0.10. The token limit had cut the reply after a line break and spaces. The chat template trims a reply, so the next prompt did not have the line break that the engine had read, and the recurrent state cannot go back.

The loop checks tokens in cycles, and the rows of the last one join the state only when the reply ends. It now leaves out those that hold a part of the white space at the end of the reply. In 1,130 recorded replies cut at 1,024 tokens this concerns 15, always with one token, and the trimmed text goes on from what the engine then holds. This needs no copy, no memory and no kernel, and the last token of a reply no longer waits for that commit.

The tests cover white space in the reasoning, in the answer and before the end of a turn, and in the emulator the bits after such a reply equal those after one that ends a token earlier. The second turn is not timed with the change. [QWEN4-46](../investigations/qwen4-46.md) has the history.

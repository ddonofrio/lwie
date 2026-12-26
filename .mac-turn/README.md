# The Mac turn of issue 189 (PR 216)

About 50 minutes on the steady testbed, on the joined tree 283ae761 (its device tests pass on the Mac mini) with the commit of `measure.bundle` on top. `texts.py` makes the prompts, `turn.py` runs everything, `pairs.py` gives the table. `rows.py` counts the cycles by number of rows for issue 220 (its thread waits for the output). `old/` holds what came before; do not use it.

1. `lengths`: passes of 1, 2, 4 and 8 rows at four lengths, two visits each, first with their missing experts and again with all in memory. The prices of the table are the slope over the rows of the second reading less the one at 1,000 tokens.
2. `pairs-1` to `pairs-4`: replies of 512 tokens with those prices and the corrected limit (`1x4+3`) beside main's loop (`1x4+3o`), at 4,000, 32,000 and 97,000 tokens, three texts, launch sampling, arms in ABBA order. The first visit of each arm to a text does not count. That leaves 24 replies an arm and text at 97,000 tokens, 16 at 32,000 and 12 at 4,000. Expected error of the mean over the texts: 0.8%, 1.0% and 1.2%.
3. `small`: the same at 1,000 tokens with a store of 6,614 slots, so that experts are missing (asked by the review).

Rules fixed before the run:

- The change goes on if the 95% interval over the three texts at 97,000 tokens lies above 1, and at no other length does it lie below 1. No single text may lose with its interval below 1.
- Otherwise it stays off. If only the interval at 97,000 tokens holds 1, the result is reported as not resolved.
- A refused process counts in no figure, is reported, and runs once more (`turn.py ... LABEL`).
- The arms differ in two things, the prices and the limit. The turn does not tell them apart.

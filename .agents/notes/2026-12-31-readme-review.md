# Correct the README after an independent review

## Problem

An independent reader compared the README of 0.59.19-beta with the closed reports. Every figure matched. Some sentences could mislead a first-time reader:

- The Splash part had lost the limit of the first token: the large gain holds for prompts of about 40 tokens, and from 4,000 tokens on it is 6% to 10%.
- "This build passes the output fidelity protocol" could be read as the version at the top of the page. The protocol ran at 0.59.3-beta.
- The oMLX part gave a lead of 0.1% as a gain and did not say how much larger it is on code.
- It did not say that LWIE is timed through its SDK and oMLX through its HTTP service.
- Its two charts named 1 to 5 rounds of oMLX. The values that they show rest on 1 or 2.

## Change

The README states these limits. [account.py](../../benchmarks/results/omnicoder-omlx-m5-pro/protocol/account.py) writes the oMLX part and counts the rounds that a chart of the front page shows. Both charts were drawn again from the published values.

## Validation

The tests of the oMLX study and its `reproduce` passed. No CSV file, value or other chart changed, and nothing was measured.

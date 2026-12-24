# Share between fewer blocks when prefix copies fill the memory allowance

The maintainer allows about 1 GB above llama.cpp. With the prediction head, three prefix copies and the default sharing of prompt blocks, LWIE peaked 1.02 GB above it at 9,313 tokens and 1.11 GB at 97,452.

llama.cpp maps its weights, so its peak depends on the file cache. After a run of another program it holds about 9.66 GB of the file, and after a run of its own 9.81 GB. The comparison uses the first state, which gives llama.cpp the lower peak. The earlier figure of 0.96 GB at 97,452 tokens came from the second.

When the head and three copies are loaded, the automatic count now selects three blocks from 7,169 to 32,000 tokens and six from 90,000 on. Each block less takes 67 MB off. Other prompts keep four, because the fourth block is short there or the cache of llama.cpp has grown.

A first version ended the range of three at 12,288 tokens and also covered shorter prompts. At 12,500 tokens the peak passed the limit again, and at 7,500 three blocks took 92 ms longer than four. That cost remains from 7,169 to 8,224 tokens.

The device then measured 0.90 to 0.99 GB with the final counts. Prefix reuse is confirmed and on by default. Results are in [PREFIX-01](../investigations/prefix-01.md).

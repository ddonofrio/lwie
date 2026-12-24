# Share between three blocks when prefix copies fill the memory allowance

The maintainer allows about 1 GB above llama.cpp. With the prediction head, three prefix copies and four shared prompt blocks, a prompt of 9,313 tokens peaked 1.003 GB above it. The automatic count now selects three blocks up to 12,288 tokens when the head and three copies are loaded. That needs 67,108,864 bytes less.

Two blocks also fit, at +0.82 GB, but cost more expansions. From 8,225 tokens to that limit, three and four blocks expand every tensor twice, so the prompt should take the same time. Prompts of exactly four full blocks, from 6,145 to 8,224 tokens, expand twice instead of once. llama.cpp's own peak grows with the prompt, which makes room for four blocks again above the limit.

The counts and layouts have host tests. The device checks, the new peak and the time are in [PREFIX-01](../investigations/prefix-01.md) once measured.

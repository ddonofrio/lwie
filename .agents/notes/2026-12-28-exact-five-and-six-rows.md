# Give passes of five and six rows a width of their own

A step with four drafts verifies five rows, and the engine ran them in the exact kernels of eight. The products of eight rows take 45.3 ms on the M5 Pro and those of four 30.7, so three empty rows cost most of the difference. It is the main reason why prose with four drafts generated slower than llama.cpp in report v4.

The exact kernels are now also built for five and six rows, from the same template, with their own shapes. The products of five rows take 31.6 ms, and every value keeps the bits of the one-row kernel. A joint pass takes these widths too, unless the matrix units run it. The check of the lane plan now requires the best plan of all, because a long context can make more drafts pay, not fewer.

Whole passes at 10,000 tokens take 37.0 ms with five rows and 39.7 with six, against 50.6 with eight. Prose with four drafts goes from 37.3 to 47.9 tokens/s, and llama.cpp gives 40.4 in the same session.

Under the ordinary load prose lost 1%, because the policy took chance hits for a better acceptance and asked for a fourth and fifth draft too often. A lone request now keeps an estimate that starts as quick as before and settles as a mean does, and prices each draft by the vocabulary that makes it. An estimate that was slow from the start made short code replies wait for long drafts, so it did not go in. The ordinary load gains about 2% on prose and on a conversation and 1% on code, and code takes as long as before to its first 64 and 128 tokens. [SPEC-06](../investigations/spec-06.md) has the figures and the open work.

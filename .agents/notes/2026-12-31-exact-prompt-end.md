# Read the last positions of a prompt in one exact pass

A prompt whose length leaves 1 to 15 positions after its last tile ran them in blocks of four, and each block read all the weights again. `end_pass` gives them to the pass that already ends the prompt, with the final position. That pass has the arithmetic of plain steps ([PREFILL-08](../investigations/prefill-08.md)).

It is the first served form that changes a result, because the blocks of four round differently. Its [check](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms_check.rs) first asked that the distance from plain steps not grow at all on average over 30 lengths, and it grew by 0.2%, within the spread. So 60 other lengths decided, by a rule set before they ran: the 95% interval of the mean may reach 2% more at most, no length may grow by more than half, and the first tokens may agree no less often. The interval was 1.1% less to 0.1% more, the largest growth 5%, and every first token agreed. Sixteen replies of 1,024 tokens stayed the same.

Measured on the M5 Pro, the GPU time of a prompt falls by 153.7 ms at 10,000 tokens, 181.4 at 30,000 and 227.6 at 50,000.

# Read the last positions of a prompt in one exact pass

A prompt whose length leaves 1 to 15 positions after its last tile ran them in blocks of four, and each block read all the weights again. `end_pass` gives them to the pass that already ends the prompt, with the final position. That pass has the arithmetic of plain steps ([PREFILL-08](../investigations/prefill-08.md)).

It is the first served form that changes a result, because the blocks of four round differently. Its [check](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms_check.rs) first asked that the distance from plain steps not grow at all on average over 30 lengths, and it grew by 0.2%, within the spread. So 60 other lengths decide, by a rule set before they ran: the 95% interval of the mean may reach 2% more at most, no length may grow by more than half, and the first tokens may agree no less often. Sixteen replies of 1,024 tokens must also stay the same.

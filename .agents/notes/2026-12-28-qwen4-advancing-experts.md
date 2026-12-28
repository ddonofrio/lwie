# The routed experts of a long Qwen4 prompt are added once

A prompt of 16,000 tokens gives its first token 52 ms sooner, 1.0%, with the same bits and the same memory. [QWEN4-90](../investigations/qwen4-90.md) has the times.

- `Forms::ONE_SUM`: a block that runs its experts in several parts adds them once, after the last part. A block with all its experts in the store has one part and keeps its sum there.
- `ExpertForm::advances`: a lane finds its place in a matrix once and then adds to it.
- The sum that loads eight outputs at once showed no gain and is out.
- Running the first half of a prompt 8 or 10 blocks ahead brings nothing over 6 ([QWEN4-88](../investigations/qwen4-88.md)).

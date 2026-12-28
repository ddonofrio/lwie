# The routed experts of a long Qwen4 prompt are added once

A prompt gives its first token 1.0% sooner at 4,000 and 16,000 tokens and 0.6% sooner at 1,000, with the same bits and the same memory. At 64 tokens no difference shows. [QWEN4-90](../investigations/qwen4-90.md) has the times.

- `Forms::ONE_SUM`: a block that runs its experts in several parts adds them once, after the last part. A block with all its experts in the store has one part and keeps its sum there.
- `ExpertForm::advances`: a lane finds its place in a matrix once and then adds to it.
- The sum that loads eight outputs at once showed no gain and is out.
- Running the first half of a prompt 8 or 10 blocks ahead brings nothing over 6 ([QWEN4-88](../investigations/qwen4-88.md)).

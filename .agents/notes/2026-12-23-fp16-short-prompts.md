# Use FP16 prompt blocks from 33 tokens

The device timing of the [short prompt routes](../investigations/prefill-06.md) showed that FP16 operands, used from 257 IDs until now, take half the time from 64 to 256 IDs: 210 ms against 431 ms at 128. The [route limit](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs) is now 33 IDs, right after the exact passes. The FP32 routes keep their limit of 257, because their CPU share only pays from there.

One device check failed and changed. It compares the model's state after a prompt that feeds the prediction head with one that does not. Since the exact passes arrived, only the second kind uses them at 20 IDs, so the two differ in rounding. The served path never feeds the head during the prompt. The check now runs both prompts on the blocks.

The other 24 device checks passed, and the output equalled `main` at eight prompt sizes. FP16 operands below 257 IDs still need their own output checks, which this change adds.

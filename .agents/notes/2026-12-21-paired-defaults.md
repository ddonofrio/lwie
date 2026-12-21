# Enable exact projection reuse and five-bit screening for eligible pairs

The native Qwen3.5 compute library enables both techniques during ordinary two-lane setup. Session options and environment switches control each technique independently. Counters track the GPU passes that use them. The [device checks](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-paired-generation-defaults) cover exact IDs and scores, prefill reuse, setup order and opt-outs. Single-sequence inference and verification retain their own selection paths.

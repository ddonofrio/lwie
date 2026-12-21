# Make prompt width and chunked reader settings local to each model

Exposed the [model controls](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#model-local-tuning) through module options. Both default to the same automatic selection. Fixed-width and reader choice validation passed in four module tests. Kept the arithmetic and kernel sources intact. Removed references to external working notes from compute comments.

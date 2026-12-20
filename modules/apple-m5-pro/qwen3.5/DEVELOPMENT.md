# Developing Qwen3.5 on Apple M5 Pro

Use the [module workflow](../../DEVELOPMENT.md) and [research method](../../research.md). Keep the [compute checks](compute/DEVELOPMENT.md) independent of SDK loading. Run the synthetic tensor tests before device work. For a profile change, verify template text, IDs, sampled output with a fixed seed and deterministic output separately.

Serialize full-model tests on an idle M5 Pro. Measure one resident instance. Separate fresh and reset requests and record Metal allocation at readiness and after each request. Preserve the reference workload and pin new baselines before changes to kernels, arithmetic, storage or delivery.

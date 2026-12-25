# Splash's order of the codes for the Qwen4 experts

[Issue #193](https://github.com/ddonofrio/lwie/issues/193) asks whether the routed experts run faster when gate and up lie in the store as Splash keeps them: 64 outputs side by side for each 32 inputs.

`expert::Layout::Wide` is that order. The expert step, the prompt pass and the store take it from `expert_step::Options::layout`, and `Layout::STORE` stays the default. It keeps every bit of the results, and a missing expert pays no extra byte for it. [QWEN4-86](../investigations/qwen4-86.md) has the hypothesis and will have the times.

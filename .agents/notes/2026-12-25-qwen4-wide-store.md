# Leave Splash's order of the codes out of the Qwen4 expert store

[Issue #193](https://github.com/ddonofrio/lwie/issues/193) asked whether the routed experts run faster when gate and up lie in the store as Splash keeps them, 64 rows side by side for each 32 inputs.

A prompt gains about 1 ms, and a reply loses 0.06 ms in each pass of one row. The store has one order for both, so the present one stays. A second order that keeps the bytes of a row together is level in both. No kernel changed. [QWEN4-86](../investigations/qwen4-86.md) has the times.

`expert_step_time` stopped with an error when only the passes alone followed a pass that read experts. It now runs that pass twice.

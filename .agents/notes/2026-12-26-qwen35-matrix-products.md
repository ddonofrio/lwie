# Multiply eight rows of Qwen3.5 in the matrix units

Date: 2026-12-26

With eight requests at once a step of LWIE takes longer than one of llama.cpp, because the exact products read the weights once for every four rows. [Issue #223](https://github.com/ddonofrio/lwie/issues/223) asks for products that read them once.

- **The kernels use the matrix units**, as Qwen4's do, and not the 8×8 SIMD-group matrices of llama.cpp. They cover the four weight layouts of Qwen3.5 as they lie in memory, so nothing is rewritten at load.
- **They are on in sessions of five sequences or more on the M5 Pro**, for passes of five to eight sequences with one token each. `LWIE_SPEC_MATRIX=0` turns them off. They round, so a pass of one sequence never uses them.
- **A probe runs before their first use.** The kernels write operands by their place in each lane, which Metal does not promise. If small integers do not multiply right, the exact kernels stay.
- **Validation.** On the Mac a step of eight requests of 10K falls from 60.7 to 49.7 ms, at least 99.85% of the first choices are those of plain steps, and eight replies equal the reference. [SPEC-03](../investigations/spec-03.md) has the runs.

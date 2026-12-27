# Time the prompt pass of Qwen4, and collect its faster kernels

Date: 2026-12-25

The first run of the prompt pass on the real model keeps the predictions and takes about twice Splash's time ([report](../../benchmarks/results/qwen4-prompt/README.md)). The device computes for more than 99% of a prompt, so the work goes to the kernels, in issues 169 to 173 and 175.

- **A stage is a command of its own.** `Options::apart` ends a command after each stage, and Metal's own times of the commands then add up to the whole. That costs 2%, and needs no counter inside a pass. Without the option nothing changes.
- **Each new form of a kernel has a switch** in `prompt::Forms`, and the kernel that it replaces stays. Several threads write kernels for the same pass at once, and one process can then time any set of them. A form joins `Forms::BEST` when the whole prompt gains.
- **Priming stays off.** The run that should decide it had a control without a missing expert, so it measured only the cost.

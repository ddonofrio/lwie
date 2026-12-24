# LWIE benchmark after v0.0.1

This folder holds the second OmniCoder-9B Q8_0 study on Apple M5 Pro. It repeats the [v0.0.1 report](../omnicoder-m5-pro-v2/report.md) on LWIE 0.5.0-alpha and compares both versions. [Issue #57](https://github.com/ddonofrio/lwie/issues/57) defines the request.

**State.** Both rounds ran on 24 December 2026 at `c079d8c`. The control points show that the machine processed prompts faster than on 21 December, so part of each gain in prefill and request time over the published values may come from the machine. Generation passed every check. The [report](report.md) and the repository README state this limit.

- [Method](method.md): what is measured, what is reused and how the reused values are checked
- [Reproduction](reproduce.md): the commands for the device run and the offline rebuild
- [Maintenance](DEVELOPMENT.md): how to change and test the scripts
- [STOCK-02](../../../.agents/investigations/stock-02.md): the journal entry

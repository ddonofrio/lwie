# Pin the settings, the CLI keys and the power traces

[Issue 287](https://github.com/ddonofrio/lwie/issues/287). The code already behaved as these tests say.

- The [SDK test](../../sdk/src/tests.rs) of numeric options counted ten of them. It now names the ten that have to be there, and a new option may join. The inspection test is named for what it proves: an inspection asks the module for no check. It had promised settings that would not load, but its file loads.
- A [CLI test](../../cli/src/main.rs) refuses a setting given twice under an alias, by a flag and `--set`, or as null first. It also takes a value with an equals sign and refuses a blank key or value.
- The [power traces](../../benchmarks/tests/test_metrics.py) gain a constant power, an interval without width, a repeated time and a negative power. The triangle stays, because a constant power cannot tell trapezoids from rectangles.

The seed cases of the issue came with the [seed for each request](2026-12-29-seed-for-each-request.md).

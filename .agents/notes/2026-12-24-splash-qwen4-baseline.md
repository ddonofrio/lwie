# Measure the speed and memory of Splash with Qwen4-35B-A3B

[Issue #42](https://github.com/ddonofrio/lwie/issues/42) asked for the number LWIE has to beat and the memory figures behind its 1 GB allowance. The [report](../../benchmarks/results/qwen4-splash-baseline/README.md) replaces the uncontrolled record of 2026-12-22.

With the launch defaults, Splash 1.9.1 generated a median of 112.2 and 113.1 tokens/s on the two code prompts and 101.7 and 104.3 on the two prose prompts, over 64 visits each in four fresh processes. Its processes peaked at 18.11 GB in a short request and 19.03 GB at 100,000 tokens, with level swap.

The rate follows the accepted tokens, which follow the text. Temperature 0 was no quieter in three of four prompts. The run count stopped at 64 by decision, short of the noise budget of 0.4 tokens/s. A later comparison detects a true difference of 2 tokens/s about four times in five on prose. It takes 2.9 on `code` and 8.5 on `code-new`.

The change adds the [client](../../benchmarks/tools/splash.py) with its [test](../../benchmarks/tests/test_splash.py) and closes [QWEN4-10](../investigations/qwen4-10.md). Every visit ran with the client's sampler active. A later check with a smaller expert store found 2.4 tokens/s less with it (0.6 to 4.3). Splash plans that smaller store when the disk has less than about 14.2 GiB free. The engine is unchanged. The version moves to `0.7.1-alpha`.

Validation: the client's Python tests, the script tests and `python3 -B scripts/check_docs.py`. The Cargo steps of `./scripts/check` were skipped, because another measurement was due on the Mac and a build would have disturbed it. Continuous integration runs them.

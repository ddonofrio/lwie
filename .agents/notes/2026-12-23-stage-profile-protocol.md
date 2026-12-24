# Measure the stages of the Splash baseline

Issue [#29](https://github.com/ddonofrio/lwie/issues/29) asks for the device figures that settle [SPLASH-07](../investigations/splash-07.md) and [SPLASH-03](../investigations/splash-03.md). The engine already records what they need. This change adds [the reader of its logs](../../scripts/stage_profile.py) and the [protocol](../../modules/splash/baseline.md#the-first-three-measurements) with its commands, decision rules and acceptance checks.

Two findings shaped it. The step profile adds all layers of a shape together, so it cannot separate recurrent from attention projections. It also ends a command buffer at each stage, which can bias the shortest products by more than the margin of the decision. An existing check that times whole families in one command buffer decides instead.

The maintainer's rule for measurements also applies: a technique is discarded only where it cannot gain, after looking for a better approach, and is enabled where it pays. The decision rules therefore judge each pass width and length by itself.

The protocol follows the shared weight expansions of [SPLASH-02](../investigations/splash-02.md). One expansion now serves several prompt blocks, so prompt shares are read over the whole prompt, and the 300-token prompt, which has one block, joins the run. The plain step and its products are unchanged. Repeated prompts run with prefix reuse off.

The device run took place on 2026-12-24 at 9ebc85d. The [results](../../modules/splash/baseline.md#results-on-the-m5-pro) open SPLASH-03 for contexts above about 25,000 tokens and leave SPLASH-07 open with a small bound. The 1% spread criterion failed. It compares the range of the samples, which more rounds can only widen, so the protocol now asks for more processes instead, a correction made after the run.

Validation: `python3 -B -m unittest discover -s scripts` on Linux with synthetic logs, and the commands of the protocol on the M5 Pro. The engine is unchanged.

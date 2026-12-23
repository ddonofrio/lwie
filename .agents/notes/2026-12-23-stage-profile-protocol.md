# Prepare the stage measurements of the Splash baseline

Issue [#29](https://github.com/ddonofrio/lwie/issues/29) asks for the device figures that settle [SPLASH-07](../investigations/splash-07.md) and [SPLASH-03](../investigations/splash-03.md). The engine already records what they need. This change adds [the reader of its logs](../../scripts/stage_profile.py) and the [protocol](../../modules/splash/baseline.md#the-first-three-measurements) with its commands, decision rules and acceptance checks.

Two findings shaped it. The step profile adds all layers of a shape together, so it cannot separate recurrent from attention projections. It also ends a command buffer at each stage, which can bias the shortest products by more than the margin of the decision. An existing check that times whole families in one command buffer decides instead.

The maintainer's rule for measurements also applies: a technique is discarded only where it cannot gain, after looking for a better approach, and is enabled where it pays. The decision rules therefore judge each pass width and length by itself.

The protocol follows the shared weight expansions of [SPLASH-02](../investigations/splash-02.md). One expansion now serves several prompt blocks, so prompt shares are read over the whole prompt, and the 300-token prompt, which has one block, joins the run. The plain step and its products are unchanged. Repeated prompts run with prefix reuse off.

Validation: `python3 -B -m unittest discover -s scripts` on Linux with synthetic logs. The engine is unchanged. The device run is pending and waits for issues #23, #27, #28 and #30 on `main`.

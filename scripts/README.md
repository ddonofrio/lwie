# Contributor checks

Run `./scripts/check` from the repository root. See the [development guide](DEVELOPMENT.md) to add a check.

- [check](check) runs the common checks locally, before a push and in CI. It includes the [Qwen4 compute library](../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md) on every system, and the Qwen3.5 one on macOS, where its tests also compile with two smaller feature sets. The [pipeline catalogue](../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#add-a-pipeline) of the latter also runs on Linux, in eight feature sets.
- [check_docs.py](check_docs.py) checks tracked guides, relative links, heading anchors, module guides, the root README as the GitHub homepage, Markdown whitespace, the note index and the investigation journal, where each entry needs an index link and one status line. The staged mode also verifies the change record.
- [stage_profile.py](stage_profile.py) turns the engine's stage profiles into read rates and shares for the [Splash baseline](../modules/splash/baseline.md#commands). [test_stage_profile.py](test_stage_profile.py) covers it with synthetic logs.
- [splash_profile.py](splash_profile.py) adds a buffer trace to a copy of Splash and reads its [decode profile](../modules/apple-m5-pro/qwen4/splash-profile.md). [test_splash_profile.py](test_splash_profile.py) covers it with synthetic logs.
- [splash_store.py](splash_store.py) adds a read-ahead threshold and depth to a copy of Splash and [compares expert store sizes](../modules/apple-m5-pro/qwen4/memory-budget.md) cycle by cycle. [test_splash_store.py](test_splash_store.py) covers it with synthetic runs.
- [cycle_profile.py](cycle_profile.py) reads the [profile of LWIE's own Qwen4 cycle](../modules/apple-m5-pro/qwen4/cycle-profile.md) and sets it beside Splash's. [test_cycle_profile.py](test_cycle_profile.py) covers it with made cycles.
- [test_docs.py](test_docs.py) uses small in-memory trees to exercise broken and valid links.
- [service_test.py](service_test.py) exercises a daemon with the [native test fixture](fixture/README.md), a numbered terminal choice and model release while a stream is active.
- [build](build) produces the release CLI, daemon, fan helper and both Metal modules in `target/release`. The [launcher](../lwie) runs it when one of the programs or modules that it needs is missing. [test_launcher.py](test_launcher.py) covers the launcher with a build script that only writes files.
- [prediction_head.py](prediction_head.py) writes the [prediction head](../modules/apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) beside a model, or inside its folder of safetensors, from its pinned donor and checks the digest. [test_prediction_head.py](test_prediction_head.py) covers it with a small synthetic donor.
- [openai_client.py](openai_client.py) exercises the installed OpenAI Python client against an isolated daemon after the workspace build. Run `python3 -B scripts/openai_client.py` in an environment with the OpenAI package.
- [anthropic_client.py](anthropic_client.py) does the same with the installed Anthropic Python client.
- [held_output.py](held_output.py) asks a running service with a real model for JSON and forced calls, and checks each reply against [what it declares](../modules/grammar/README.md).
- [replay.py](replay.py) compares a local deterministic stream to independent token IDs and output bytes. See the [service measurement procedure](../daemon/DEVELOPMENT.md#replay-a-loaded-request).

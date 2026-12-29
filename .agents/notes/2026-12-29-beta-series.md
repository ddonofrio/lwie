# Prepare the complete Qwen3.5 series of the beta

The maintainer ordered the complete series of both models to close the version ([issue #283](https://github.com/ddonofrio/lwie/issues/283)). The [fourth study](../../benchmarks/results/omnicoder-m5-pro-v5/README.md) measures Qwen3.5 beside llama.cpp with one LWIE revision.

- One program runs every case and samples the wired memory in the same processes. The third study used four programs and several revisions.
- A process answers one request. Only 10K and 110K keep the second one, which gave nearly the same values in the third study.
- New cases: several requests of prose, and a prompt of 125K tokens.
- The driver of several requests has its own installer, because the module now checks a load before it reads the weights.

Tests rebuild every value from a synthetic work folder and install the driver into the checked-out sources. A type check of that driver for macOS passed. The device run is open.

[measure.sh](../../benchmarks/results/beta-series/measure.sh) runs the short fidelity and memory measurements before the series. It is written again, because the first one was lost with a shared folder. It ran on Linux with stand-ins for every program that it calls, and not on the Mac yet. [The checklist](../../benchmarks/results/beta-series/checklist.md) and [the runbook](../../benchmarks/results/beta-series/runbook.md) come back the same way.

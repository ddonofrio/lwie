# Apply the output rule to the Splash verdicts

The first draft of the [Splash study](../../modules/splash/README.md) asked the maintainer to set a divergence limit for two techniques that round values: int8 prompt operands and the 8-bit K/V cache. The maintainer answered that the [research method](../../modules/research.md) already decides it. An improvement stays when it preserves outputs, quality, latency and memory across the other supported cases.

The [prefill](../../modules/splash/prefill.md) and [K/V cache](../../modules/splash/kv-cache.md) records now require token IDs and delivered bytes equal to the current path, greedy and sampled with a fixed seed. Each technique enters for the cases where that holds and stays out for the rest. Value deviations in stored state are recorded as diagnostics and carry no allowance.

Validation: `python3 -B scripts/check_docs.py` on Linux.

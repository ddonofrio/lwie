# Check the cost of the sampler in the Splash baseline

The [baseline of Splash](2026-12-24-splash-qwen4-baseline.md) with Qwen4-35B-A3B left one question open: whether the client's own sampler slows the engine it measures. Two checks of 64 alternating visits answered it as far as they can. The [report](../../benchmarks/results/qwen4-splash-baseline/README.md#sampler) holds both.

The first check found 2.4 tokens/s less with the sampler (0.6 to 4.3), but its process had 5,637 expert slots and the baseline had 6,614. Splash had turned its SSD cache off because the disk had only 11.0 GiB free. By its source, this launch needs 14.15 GiB for the larger store.

With 49 GiB free, the repeat planned 6,614 slots again, which confirmed that explanation, and reproduced the baseline's rate. It detected no cost: −0.9 tokens/s with the sampler (−4.0 to +2.2) and −0.07 ms per cycle (−0.37 to +0.23). A cost of up to 3.3% of the rate stays possible. The published figures are unchanged.

Later comparisons use the same client and sampler for both engines, and confirm the slot count at every start. [QWEN4-10](../investigations/qwen4-10.md) records the plans. The engine is unchanged. The version moves to `0.9.1-alpha`.

Validation: the client's 10 Python tests, the script tests and `python3 -B scripts/check_docs.py` passed. Seven other benchmark test modules were skipped, because `numpy` and `jsonschema` are missing from the Mac's system Python. The Cargo steps of `./scripts/check` were skipped to keep the Mac free for another measurement. Continuous integration runs both.

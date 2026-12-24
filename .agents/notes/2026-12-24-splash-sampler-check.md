# Check the cost of the sampler in the Splash baseline and correct its per-cycle figures

The [baseline of Splash](2026-12-24-splash-qwen4-baseline.md) with Qwen4-35B-A3B left one question open: whether the client's own sampler slows the engine it measures. Two checks of 64 alternating visits answered it as far as they can. The [report](../../benchmarks/results/qwen4-splash-baseline/README.md#sampler) holds both.

The first check found 2.4 tokens/s less with the sampler (0.6 to 4.3), but its process had 5,637 expert slots and the baseline had 6,614. Splash had turned its SSD cache off because the disk had only 11.0 GiB free. By its source, this launch needs 14.15 GiB for the larger store.

With 49 GiB free, the repeat planned 6,614 slots again, which confirmed that explanation, and reproduced the baseline's rate. It detected no cost: −0.9 tokens/s with the sampler (−4.0 to +2.2) and −0.16 ms per cycle (−0.48 to +0.17). A cost of up to 4.0 tokens/s, 3.2% of the mean sampled rate, stays possible. The first check's difference lies wholly in the tokens per cycle, and the arms decoded different texts, so chance is a likely explanation. The published rates are unchanged.

The review of this change led to an error in the merged report. Its tokens and milliseconds per cycle divided by a Splash counter that leaves out the cycles that verify no draft, 16% to 19% of them with the launch's sampling. They were about a fifth too high in series L. The report now counts every cycle, and three independent counts in the recorded data agree: L `code` takes 22.4 ms and yields 2.49 tokens per cycle, in place of 27.3 and 3.08. Rates, memory and first token never used that counter. The client's summary does not use it either.

Later comparisons use the same client and sampler for both engines, count every cycle, and confirm the slot count at every start. [QWEN4-10](../investigations/qwen4-10.md) records the plans. The engine is unchanged. The version moves to `0.15.1-alpha`.

Validation: the 99 benchmark tests passed on Linux. After the correction, which changes no code, the 10 tests of the client, the 23 script tests and `python3 -B scripts/check_docs.py` passed on the Mac. The Cargo steps of `./scripts/check` were skipped to keep the Mac free for another measurement and are left to continuous integration.

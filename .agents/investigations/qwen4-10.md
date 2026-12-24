# QWEN4-10 · Measure the speed and memory of Splash with Qwen4-35B-A3B

**Status.** Confirmed · **Stage.** Device test · **Scope.** Splash 1.9.1 with the maintainer's launch settings on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-24

## Reason

Issue [#42](https://github.com/ddonofrio/lwie/issues/42), part of [#41](https://github.com/ddonofrio/lwie/issues/41), asks for the number that LWIE has to beat with Qwen4-35B-A3B and the memory figures from which its 1 GB allowance can be counted. The only earlier figures, 103.9 and 110.3 tokens/s on code, come from an uncontrolled run of 2026-12-22 that mixed cached and uncached prompts.

IDs QWEN4-01 to QWEN4-09 were used on the unmerged branch `claude/project-thread-5p556q`. This entry starts at 10 to keep them apart.

## Explanation

This is a baseline measurement. It tests no change to LWIE, so the mechanism field describes what is measured.

| Field | Record |
| --- | --- |
| Observation | Recorded on 2026-12-22: 103.9 and 110.3 tokens/s on code, 2.6 tokens and 24.4 ms per cycle, 16.81 GB allocated on the device at start out of a budget of 19.35 GB |
| Mechanism | Splash drafts with DFlash2, verifies up to sixteen rows per cycle and streams the experts that its store does not hold. Speed therefore follows the accepted share, which follows the text, and the hit rate of the store. |
| Competing explanation | A difference between visits can also come from the state left by earlier visits, from the process (its start measures the cost of each step size) or from the machine. The pilot runs in two processes to separate them. |
| Prediction | Series L between 95 and 125 tokens/s. Memory grows by about 11,040 bytes per token of context, 1.1 GB from a short request to 100,000 tokens. |
| Control | Splash itself, launched by `serve.sh` without overrides, version 1.9.1 at `4250b8664936b2cfb21d556bea517c9dfe1961a8`. The pilot is an A/A comparison between two processes. |
| Inputs | The four prompts of `measure.py` and `measure_reasoning.py`, 1,024 output tokens. Series D adds LWIE source code as a prompt of 32,000 and 100,000 input tokens. |
| Invariants | One request at a time, a fresh `cache_salt` per request, zero cached prompt tokens in every response, the expected plan of 6,614 expert slots out of 10,240 and a context of 131,072 tokens |
| Noise budget | 0.4 tokens/s, one fifth of the 2 tokens/s that the comparison with LWIE must resolve |
| Falsifier | A plan or version other than the expected one, or a visit with cached tokens, invalidates the comparison with issue #41 and is reported first |
| Measurement | Client on a monotonic clock over a kept-open stream. One warm-up visit per process, excluded from the figures and kept in the data. Pilot of 8 visits per prompt in series L and G, in each of two processes. Then n = ceil((2 s / 0.4)²) visits per prompt and series, at least 8, where s is the pilot's standard deviation. Above 64, the instrument is improved first. Series D: 3 visits per length. |
| Decision | Confirmed. The medians of series L lie between 101.7 and 113.1 tokens/s. From a short request to 100,000 tokens the K/V allocation grows by 1.09 GB and the process footprint by 0.92 GB. The noise budget of 0.4 tokens/s was missed, as the amended plan accepted. |

**Rates.** The client rate divides N − 1 by the time between the first and the last emission, as the [research method](../../modules/research.md#5-confirm-the-whole-path) defines it. An emission can hold several tokens, so the server's `predicted_per_second`, which leaves out the whole first emission, stands beside it.

### Plan for the main visits, fixed before they run

The pilot gave n between 119 and 8,607, above the ticket's limit of 64. The coordinating session decided on 2026-12-24 to stop at 64 visits per prompt and series.

- **The number to beat comes from 64 fresh visits** per prompt and series. The pilot visits stay apart and serve only the noise analysis.
- Four fresh processes of 16 rounds each. Every round holds the four prompts in series L and G, and the order rotates by one place per round. One warm-up per process is kept and left out of the figures.
- Each median gets two 95% intervals that respect the processes: a bootstrap that resamples processes and then visits inside them (10,000 draws), and Student's t with 3 degrees of freedom over the four process medians. Conclusions use the wider one.
- Every visit counts, a short one included. For `L code-new` the share of visits without reasoning and the rate of each kind stand beside the overall median and range.
- Tokens per cycle and milliseconds per cycle stand beside each rate.

## Evidence

- Issue: [#42](https://github.com/ddonofrio/lwie/issues/42)
- Raw data: `.build/qwen4-baseline-evidence` in the maintainer's checkout
- Client and its test: [splash.py](../../benchmarks/tools/splash.py), [test_splash.py](../../benchmarks/tests/test_splash.py)
- Report: [Splash baseline](../../benchmarks/results/qwen4-splash-baseline/README.md)
- **Missing.** Token IDs of the replies, which the stream leaves out, and `request_body` in `verify.jsonl` and `pilot-1.jsonl`.

## History

- 2026-12-24 · Opened with the record before the first run.
- 2026-12-24 · The plan at start equals the expected one. Pilot run in two processes: standard deviations from 2.2 to 18.6 tokens/s, no process effect beyond the range inside one process. Series D run in three fresh processes.
- 2026-12-24 · Plan for the main visits fixed before they ran.
- 2026-12-24 · Confirmed. All 512 main visits completed with zero cached tokens and the expected plan. The predictions held. The precision reached is stated in the report.
- 2026-12-24 · The coordinating session relayed how the project counts the 1 GB: option A, 20.03 GB of process footprint provided swap does not grow. Diego was asked, did not pick an option, and answered that the documentation already settles it. Option A is the project's reading of that documentation.

## Next step

Compare LWIE with Splash in interleaved processes once LWIE runs this model. Reopen if the launch changes its Splash version, model files or settings.

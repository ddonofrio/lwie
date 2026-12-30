# QWEN4-10 · Measure the speed and memory of Splash with Qwen4-35B-A3B

**Status.** Confirmed · **Stage.** Device test · **Scope.** Splash 1.9.1 with the maintainer's launch settings on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-24

## Reason

Issue [#42](https://github.com/ddonofrio/lwie/issues/42), part of [#41](https://github.com/ddonofrio/lwie/issues/41), asks for the number that LWIE has to beat with Qwen4-35B-A3B and the memory figures from which its 1 GB allowance can be counted. The only earlier figures, 103.9 and 110.3 tokens/s on code, come from an uncontrolled run of 2026-12-22 that mixed cached and uncached prompts.

IDs QWEN4-01 to QWEN4-09 were used by a design that never merged, at `3c365447`. It had estimates on paper and no measurement. This entry starts at 10 to keep them apart.

## Explanation

This is a baseline measurement. It tests no change to LWIE, so the mechanism field describes what is measured.

| Field | Record |
| --- | --- |
| Observation | Recorded on 2026-12-22: 103.9 and 110.3 tokens/s on code, 2.6 tokens and 24.4 ms per cycle, 16.81 GB allocated on the device at start out of a budget of 19.35 GB |
| Mechanism | Splash drafts with DFlash2, verifies up to eight rows per cycle with streamed experts (corrected from sixteen, the limit without them) and streams the experts that its store does not hold. Speed therefore follows the accepted share, which follows the text, and the hit rate of the store. |
| Competing explanation | A difference between visits can also come from the state left by earlier visits, from the process (its start measures the cost of each step size) or from the machine. The pilot runs in two processes to separate them. |
| Prediction | Series L between 95 and 125 tokens/s. Memory grows by about 11,040 bytes per token of context, 1.1 GB from a short request to 100,000 tokens. |
| Control | Splash itself, launched by `serve.sh` without overrides, version 1.9.1 at `4250b8664936b2cfb21d556bea517c9dfe1961a8`. The pilot is an A/A comparison between two processes. |
| Inputs | The four prompts of `measure.py` and `measure_reasoning.py`, 1,024 output tokens. Series D adds LWIE source code as a prompt of 32,000 and 100,000 input tokens. |
| Invariants | One request at a time, a fresh `cache_salt` per request, zero cached prompt tokens in every response, the expected plan of 6,614 expert slots out of 10,240 and a context of 131,072 tokens |
| Noise budget | 0.4 tokens/s, one fifth of the 2 tokens/s that the comparison with LWIE must resolve |
| Falsifier | A plan or version other than the expected one, or a visit with cached tokens, invalidates the comparison with issue #41 and is reported first |
| Measurement | Client on a monotonic clock over a kept-open stream. One warm-up visit per process, excluded from the figures and kept in the data. Pilot of 8 visits per prompt in series L and G, in each of two processes. Then n = ceil((2 s / 0.4)²) visits per prompt and series, at least 8, where s is the pilot's standard deviation. Above 64, the instrument is improved first. Series D: 3 visits per length. |
| Decision | Confirmed. The medians of series L lie between 101.7 and 113.1 tokens/s. From a short request to 100,000 tokens the K/V allocation grows by 1.09 GB and the process footprint by 0.92 GB. The noise budget of 0.4 tokens/s was missed, as the amended plan accepted. |

**Rates.** The client rate divides N − 1 by the time between the first and the last emission, as the [research method](../../modules/research.md#5-confirm-the-whole-path) defines it. The server's `predicted_per_second` stands beside it. The plan allowed for emissions of several tokens. The recorded visits show one emission per token, and the report states the bound.

### Plan for the main visits, fixed before they run

The pilot gave n between 119 and 8,607, above the ticket's limit of 64. The coordinating session decided on 2026-12-24 to stop at 64 visits per prompt and series.

- **The number to beat comes from 64 fresh visits** per prompt and series. The pilot visits stay apart and serve only the noise analysis.
- Four fresh processes of 16 rounds each. Every round holds the four prompts in series L and G, and the order rotates by one place per round. One warm-up per process is kept and left out of the figures.
- Each median gets two 95% intervals that respect the processes: a bootstrap that resamples processes and then visits inside them (10,000 draws), and Student's t with 3 degrees of freedom over the four process medians. Conclusions use the wider one.
- Every visit counts, a short one included. For `L code-new` the share of visits without reasoning and the rate of each kind stand beside the overall median and range.
- Tokens per cycle and milliseconds per cycle stand beside each rate.

### Plan for the sampler check, fixed before it runs

The coordinating session set the count to 64 visits on 2026-12-24.

- **Comparison.** G `code` with the sampler on against off: 32 visits each in one fresh process, after one warm-up that stays out of the figures. The order repeats on, off, off, on. The full `/status` and host reads before and after each visit stay in both arms.
- **Quantities.** Time per cycle is the primary one, because it varies less with the text. Tokens/s and time to the first token stand beside it. Medians are reported per arm.
- **Interval.** The unit is the block of four consecutive visits. Each of the 16 blocks gives the mean of its two sampled visits minus the mean of its two unsampled ones. The 95% interval is Student's t with 15 degrees of freedom over those differences. A bootstrap over blocks of the difference of medians, 10,000 draws, stands beside it as a check.
- **Cost.** The sampler has a cost if the t interval of the time per cycle excludes zero on the slower side, or that of tokens/s does. If both include zero, the result is "no cost detected", with the slower end of each interval as the largest cost compatible with the data. That result is a bound and leaves a smaller cost possible.
- **Smallest detectable cost.** The half-width of each interval at even odds, and the size detected at 80% from the spread between blocks.
- **Every visit counts.** A visit with cached tokens or an error is reported and stops the reading of the check. The published baseline figures stay as they are in every case.
- **Machine before the start.** Swap in use is 554.50 MB, against 280.69 MB before the main visits, and 11 GB of disk are free, against 18 GB. 84% of memory is free, pressure is normal, and no inference process runs. Chrome Remote Desktop uses about 16% of one core.

### Plan for the repeat of the sampler check, fixed before it runs

The first check ran with 5,637 expert slots. The coordinating session asked on 2026-12-24 for a repeat under the baseline's plan.

- **Same plan.** The comparison, quantities, block interval, rule for a cost and detection sizes are those of the first check: G `code`, one fresh process, one warm-up, 32 visits with the sampler and 32 without, on, off, off, on.
- **Conditions to start.** The Mac is free of other work, at least 16 GiB of disk are free, and the startup log says 6,614 slots before the first visit. If one is missing, the run stops there and is reported.
- **Reading.** Both runs are reported in full. The repeat is the one that applies to the baseline, whatever it shows. The two are kept apart and are not pooled.
- **Published figures.** They stay as measured in every case.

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
- 2026-12-24 · Follow-up to the [peer review](https://github.com/ddonofrio/lwie/pull/70). The report states the sampler, the bound on the rate, the detection odds, the source of the ceiling and the time per cycle. The client gained `--sampler`. The figures of the baseline are unchanged.
- 2026-12-24 · Sampler check run with 64 visits. The rate falls by 2.4 tokens/s with the sampler (0.6 to 4.3) and the time per cycle shows no difference. The process had 5,637 expert slots, because low free disk turned the SSD cache off. Every baseline process had 6,614. The published figures stay as measured.
- 2026-12-24 · Repeat of the sampler check run with 64 visits after the disk had 49 GiB free. The process planned 6,614 slots with the SSD cache on, as the free-disk rule predicted. No cost detected: −0.9 tokens/s with the sampler (−4.0 to +2.2) and −0.07 ms per cycle (−0.37 to +0.23). This run applies to the baseline, and its sampled median of 123.2 tokens/s matches the baseline's 123.3. The published figures stay as measured.
- 2026-12-24 · Per-cycle figures corrected after the review of [pull request 74](https://github.com/ddonofrio/lwie/pull/74). The report merged with pull request 70 divided by `metrics.speculation.cycles`, which leaves out the cycles that verify no draft: 16% to 19% of them in series L and 0% to 6% in series G. The count is now `scheduler.decode_batches`, and the host steps of the expert store confirm it in every visit. L `code` goes from 3.08 tokens and 27.3 ms per cycle to 2.49 and 22.4. The record of 2026-12-22 already used all cycles. Rates, memory and first token are unchanged, and the sampler check still detects no cost, with −0.16 ms per cycle (−0.48 to +0.17) in the repeat. That replaces the per-cycle figure of the entry above.

## Next step

Compare LWIE with Splash in interleaved processes once LWIE runs this model, with the same client and sampler and 6,614 slots confirmed at every start. Count every cycle of both engines in any figure per cycle. Keep at least 16 GiB of disk free. Reopen if the launch changes its Splash version, model files or settings.

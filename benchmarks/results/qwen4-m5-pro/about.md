**What was measured.** LWIE at commit [`0e2ab156f830edb3e2ce5f7168160c4364df708c`](https://github.com/ddonofrio/lwie/tree/0e2ab156f830edb3e2ce5f7168160c4364df708c) and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 26 and 27 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. The clock was watched by [the steady testbed](../../steady.md), with the fan at its maximum.

**That commit is not `main`.** It joins pull requests before they were merged. Against `main` at 0.54.3-alpha (`36597bab`) it also has:

- `router_near` and `router_direct` (issue 211), on in every reply here. They give the same bits in less time. Their own measurement gives 2.1 ms less to the first token at 1,025 tokens, 8.9 at 4,000 and 49 at 32,000, so `main` should be slower by about that, which by arithmetic changes no standing here.
- The reuse of a prompt's start (pull request 132), turned off here.
- The passes and the SSD reads of each reply that the service reports for this comparison (pull request 135).
- Forms that are off: commands before their turn (issue 123), expert tiles of 16 rows (issue 139), a shorter recurrent step (issue 160).

`main` itself was not measured.

**Its settings are not the default ones.** LWIE ran with prefix reuse off (`prefix_snapshots` 0) and without the file of expert uses. By default it keeps up to three copies of a prompt's state, which take the place of up to 117 experts, and fills its store from that file. The default was not measured, so its speed and its memory against the ceiling are not known from this report. [Issue #95](https://github.com/ddonofrio/lwie/issues/95) stays open for those runs.

**The memory ceiling** of 20.03 GB is Splash's peak at 100,000 tokens in [the baseline](../qwen4-splash-baseline/README.md) plus 1 GB, one limit for every length. At shorter prompts LWIE can therefore use more than 1 GB above Splash and stay under it.

**Two rules of the plan are not met.** Swap must not grow, and it grew in both engines: in LWIE by 0.1 to 4.4 MiB in 17 of the 40 counted processes and by 125.9 MiB in one that is not counted, in Splash by 191.3 MiB in one of the 48 counted. The rule stays as it was set, so the memory goal fails. [Issue #236](https://github.com/ddonofrio/lwie/issues/236) looks for the cause. And after the last block of visits that the plan allows, half of the 95% interval is 4.91 tokens/s on `code-new`, where 3.5 were wanted, and 2.55 on `code`, where 2.5 were. Both differences are more than ten times as large.

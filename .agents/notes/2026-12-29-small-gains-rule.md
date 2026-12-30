# State that every measured gain goes in

The maintainer's rule, that any net gain with the same output goes in and is on by default however small, stood only in the [research guide](../../modules/research.md). [AGENTS.md](../../AGENTS.md) states it now too, because every agent reads that file first.

The occasion was the last measurements before the beta. [Issue 294](https://github.com/ddonofrio/lwie/issues/294) was reported as "no gain" from a count that missed the target of the issue, before anything was timed. The sweep of [issue 295](https://github.com/ddonofrio/lwie/issues/295) asked for 1%, and so left out the vocabulary at 2 and 4 rows, 0.7% to 0.9% lower in all four processes, and attention at 4 rows, 0.05% to 0.3% lower.

Both are open again. The [rules of these runs](https://github.com/ddonofrio/lwie/blob/claude/project-thread-nj20oc/benchmarks/results/beta-forms/README.md) name no lowest gain any more, a timed run of issue 294 waits in the queue, and whole passes with the smaller shapes follow it.

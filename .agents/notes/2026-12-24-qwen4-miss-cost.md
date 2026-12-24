# Cut what a missing Qwen4 expert costs

[Issue #131](https://github.com/ddonofrio/lwie/issues/131) asks for cheaper and fewer reads of missing experts. [QWEN4-57](../investigations/qwen4-57.md) has the plan of the runs.

## Choices

- **Threads that watch only while a pass runs.** `Reading::awake` threads look at a counter instead of sleeping, from the first block of a chain until it has finished. One missing expert has three spans, so two of them and the caller read it without a call that wakes a thread. The guard ends with the chain, also when the chain is lost.
- **They keep the order of the queue.** A thread that watches takes its work from the same place as one that sleeps, so the oldest read still goes first. The read-ahead of issue #107 has its own order for guesses. The version for that queue is in commit `975bcfe7` with its tests.
- **Off until measured.** Both settings, `awake` and `urgent`, keep the present behavior by default.
- **A new process fills its store by the uses of earlier replies.** The count reads 185 experts in place of 1,092 in the first 256 tokens. The file has the summed chances and not the counts of each reply, so it stays at 41 KB however many replies it has seen. It is off until `Settings::uses` names a file. The service chooses the place, and the first process of all has no file.
- **The prompt pass can hand over what it has read.** `Slots::encode_from` converts from a room of the caller, so the prompt's experts need no second read.
- **No refill between requests yet.** It fails the rule of the issue after a reply of the same kind.

## Open work

Nothing has run on a Mac. Answering gate and up before down waits for a sign that the three spans arrive far apart.

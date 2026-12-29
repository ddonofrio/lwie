# Cut what a missing Qwen4 expert costs

[Issue #131](https://github.com/ddonofrio/lwie/issues/131) asks for cheaper and fewer reads of missing experts. [QWEN4-57](../investigations/qwen4-57.md) has the plan and the results.

## Choices

- **Reader threads that stay awake are out.** They and a higher class of service were built, timed and removed. No pass became faster, because the pause slows the SSD's side and not the wake of a thread. The code is in commit `a3247e1a`, and a version for the queue of issue #107 in `975bcfe7`.
- **Small reads keep the SSD from resting.** A thread reads one page every 100 µs during a pass and for 20 ms after it, which covers the draft and the host's work before the next pass. No caller has to say when a reply ends, and an idle engine reads nothing. They are on by default: replies took 0.4% to 1.7% less time, and 0.9 ± 0.3% in 72 pairs within processes. The process used about 8% more energy by the system's counter, and the machine showed no clear change. The plan of that run would have turned them off, because the machine's energy could not be shown to rise by less than 1%. The review and the coordinator set that rule aside after the run: rule 1 of AGENTS.md asks for the fastest verified configuration, and no document makes energy a condition.
- **A new process fills its store by the uses of earlier replies.** On the Mac mini the first 256 tokens of a new process run 6% to 12% faster, and the prompt takes 0.11 to 0.17 s less. The file has the summed chances and not the counts of each reply, so it stays at 41 KB however many replies it has seen. A number of the model is in the file, because a key means nothing for another model. A thread of its own writes it, because the service sends its last event after `end_reply`, and one write of eight took 5 ms. It is off until `Settings::uses` names a file. The service chooses the place, and the first process of all has no file.
- **The prompt pass can hand over what it has read.** `Slots::encode_from` converts from a room of the caller, so the prompt's experts need no second read.
- **No refill between requests yet.** It fails the rule of the issue after a reply of the same kind.
- **Earlier replies count half past a weight of 16.** The rule that was fixed before the count would have kept 64, for 4 to 14 reads less at a start without a change of habit. 16 saves 54 to 150 reads at each start after one. This was chosen after seeing the count. A longer memory may be worth more with a wider variety of texts than the recordings have.

## Open work

Reading only while experts are missing would lose most of the gain, because half of it is the host that hears the end of a pass sooner and most of the rest is the n-gram rows. A shorter hold waits for a host that polls ([issue #123](https://github.com/ddonofrio/lwie/issues/123)). A long prompt is not covered either. Answering gate and up before down waits for a sign that the three spans arrive far apart.

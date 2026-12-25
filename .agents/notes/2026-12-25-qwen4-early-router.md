# Take the early router of the Qwen4 experts out

The router could start beside the mix that writes its rows, in passes of 3 and 4 rows ([the decision to add it](2026-12-24-qwen4-tails.md), off). The review asked first whether its gain survives the short code of the mixes.

It does not. The device takes 0.02 to 0.07 ms less, and the pass 0.01 to 0.08 ms more from the call to the result, on each of three texts at both sizes ([results](../../benchmarks/results/qwen4-tails/README.md#the-router-on-the-engine-of-25-december)). So `Form::early_route`, the counts in shared memory, the counting half of the mixes and `verify_pass early-route` are gone. Its test had also begun to fail at times on GitHub's virtual Mac, where a pass was lost. The long run that would have compared its bits is not needed. [QWEN4-50](../investigations/qwen4-50.md) is rejected.

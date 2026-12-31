# Four more prompt forms that keep the bits

LWIE still read a prompt of 10,000 tokens later than oMLX after the first six [forms](2026-12-30-prompt-forms.md). Most of the last block's work ran outside them. `narrow_queries`, `narrow_inputs` and `padded_tiles` bring it in, and `packed_recurrence` gives the recurrence of every block an order of q and k that it reads faster. All four are the default where their conditions hold, because their results are equal bit for bit.

At `61d918f1` on the M5 Pro they took 74.7 ms off the GPU time of 10,000 tokens. [PREFILL-08](../investigations/prefill-08.md) has the figures of each. The residency of the caches at load stays out until its memory is measured.

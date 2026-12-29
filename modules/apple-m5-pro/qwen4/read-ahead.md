# Reading experts ahead

[Back to the module](README.md) · Investigation [QWEN4-49](../../../.agents/investigations/qwen4-49.md) · [Issue #107](https://github.com/ddonofrio/lwie/issues/107) · [The expert store](expert-store.md)

A block that needs an expert outside the store waits for the SSD. Read-ahead guesses such an expert and reads it earlier. **It is off by default until its gain is timed on the present engine.** On the engine of 25 December the first reply of a process took 86 to 95 ms less, 2.7%, with the same text.

## Guesses

The route of a block writes what a guess needs, for each row, and the host chooses.

| Source | The guess | Time to read it | Cost on the device |
| --- | --- | --- | --- |
| `next-block` | The best absent expert of the next block's router, applied to the rows of this block. Splash guesses this way ([`ExpertStore.hpp`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/ExpertStore.hpp#L53-L63)) | One block | Reads 84 MB more weights in a pass |
| `same-block` | The best absent expert that this block did not choose, for its next pass | A whole cycle | Nothing more is read |
| `agreed` | An expert that `next-block` names and that the same block had left out in its last pass | One block | As `next-block` |

[A rule](compute/src/expert_step/ahead.rs) is a source and what differs from the defaults, as in `next-block:most=2:least=0.1`.

| Part | Meaning | Default |
| --- | --- | --- |
| `most=N` | Guesses for each block | 1 |
| `least=X` | The least weight of a guess, added over the rows. For `next-block` it is the routing weight. For `same-block` it is the weight as a share of that of the row's last expert | 0 |
| `misses=N` | Guesses only while recent passes miss N experts or more | 0 |
| `likely` | A row counts by the chance that its token stays | Rows count alike |

A pass without a rule, or under the threshold of misses, runs the route without any of this code. Issue #107 also asks for a setting `auto`. Its rule comes from the measurement. A prompt that [the prompt pass](prompt-pass.md) reads asks for no guesses: only steps and verify passes do.

## A guess has its own room

A guess waits in a room of the staging memory, in the order of the file, and never in a slot. When its block asks for the expert, the host answers with that room instead of reading. The kernels then convert it into its slot as an expert that has just been read.

- **A wrong guess evicts nothing.** It costs its read. The account of the store and its table do not know of guesses, so the same experts miss with read-ahead on and off. One recorded reply can therefore count every rule.
- **The table never changes under a running pass** except where the device already waits.
- **The price is 1.75 MB for each room**, which `Engine::load` takes from the memory that the store and the texts share, at every length. A guess for the next pass keeps its room for a cycle, so `same-block` needs 40 rooms for each guess per block. The other sources need about 8.
- A right guess saves the read. Its block still needs the host's answer and still runs the form for missing experts.

## Needed reads go first

- No thread starts a new piece of a guess, 512 KiB at most, while a needed read is open. A needed read takes a whole span in one piece, because that is faster, and a guess half of one, so that it ends sooner. The fetch of the n-gram rows counts as one.
- At most four threads read guesses.
- A block that asks for a guess in flight turns the rest of its read into a needed one. The expert is not read twice.
- A guess whose block has passed without it is dropped if its read has not ended.
- A guess whose read fails is as if it had never been made if no block has asked. If one has, the pass is lost and runs again with host steps.

## Settings and counters

`Settings::ahead` gives the rooms of an engine, none by default, and `Engine::read_ahead` the rule. The routes write guesses only if the engine was made with `Options::guesses`. `Engine::ahead` counts the guesses that began to be read, were refused for lack of a room, were used, and were still being read when their block asked, and the bytes read. The counters of the store keep an expert among the missing ones when a guess serves it.

`Engine::record_guesses` keeps the scores and the missing experts of each pass. [The development guide](compute/DEVELOPMENT.md#read-experts-ahead) has the commands that record them and count rules over them. The count takes every read as ended in time, so it is the most that a rule can avoid.

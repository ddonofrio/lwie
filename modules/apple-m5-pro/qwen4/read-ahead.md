# Reading experts ahead

[Back to the module](README.md) · Investigation [QWEN4-49](../../../.agents/investigations/qwen4-49.md) · [Issue #107](https://github.com/ddonofrio/lwie/issues/107) · [The expert store](expert-store.md)

A block that needs an expert outside the store waits for the SSD. Read-ahead guesses such an expert and reads it earlier. It pays at the start of a reply and costs time later, so a rule can end after the first tokens, and the store then has the memory of the guesses back.

**On by default:** `next-block:most=2:misses=4:first=256`, two guesses for each block in the first 256 tokens while passes miss four experts or more. With saved uses, a first reply of 1,024 tokens ends 21.8 ms sooner (0.3%), a second one of another kind 7.1 ms sooner, and a third of the same kind is level. The text is the same ([figures](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8209705996)). Held for the whole reply, the guesses took 4 to 37 ms off the prompt and the first 256 tokens and, with saved uses, added 7 to 14 ms to the next 768 ([figures](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8204922539)).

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
| `first=N` | Guesses only in the passes that begin within N tokens after the prompt | The whole reply |
| `likely` | A row counts by the chance that its token stays | Rows count alike |

A pass without a rule, under the threshold of misses or past the first tokens runs the route without any of this code. Each prompt starts the count of recent misses again, so the first pass of a reply always guesses. A prompt that [the prompt pass](prompt-pass.md) reads asks for no guesses: only steps and verify passes do.

## A guess has its own room

A guess waits in a room of the staging memory, in the order of the file, and never in a slot. When its block asks for the expert, the host answers with that room instead of reading. The kernels then convert it into its slot as an expert that has just been read.

- **A wrong guess evicts nothing.** It costs its read. The account of the store and its table do not know of guesses, so the same experts miss with read-ahead on and off. One recorded reply can therefore count every rule.
- **The table never changes under a running pass** except where the device already waits.
- A right guess saves the read. Its block still needs the host's answer and still runs the form for missing experts.

## The rooms are borrowed slots

[The prompt pass](prompt-pass.md) borrows the first slots of the store for its work. When it ends, that memory is free, and no expert has to leave for a guess.

1. The prompt gives all of it back but the window of the draft and one chunk of 32 slots after it, 54.5 MB.
2. That chunk is the staging memory for a while: 8 rooms for needed reads and 23 for guesses, 1.75 MB each.
3. The first pass that begins past `first` makes no guess. It drops the reads that are left and gives the 32 slots back, empty. If a piece of a read is still on its way there, the pass does not wait, and the next one tries again.
4. The next prompt ends the guesses too, and waits for such a piece. So does a rule that is taken away, at the next pass.

While the guesses have the chunk, the store has 32 slots less. After a prompt it has more free slots than that, and the next experts that miss take those first. So the replacement can only differ in a reply that fills them all within `first` tokens.

A guess for the next pass keeps its room for a cycle, so `same-block` would need 40 rooms for each guess per block and finds only 23. The other sources need about 8. A store that lends no slots inside, or a prompt without the prompt pass, leaves no rooms, and nothing is read ahead.

## Needed reads go first

- No thread starts a new piece of a guess, 512 KiB at most, while a needed read is open. A needed read takes a whole span in one piece, because that is faster, and a guess half of one, so that it ends sooner. The fetch of the n-gram rows counts as one.
- At most four threads read guesses.
- A block that asks for a guess in flight turns the rest of its read into a needed one. The expert is not read twice.
- A guess whose block has passed without it is dropped if its read has not ended.
- A guess whose read fails is as if it had never been made if no block has asked. If one has, the pass is lost and runs again with host steps.

## Settings and counters

`Settings::ahead` has the rule of a new engine, [`ReadAhead::START`](compute/src/expert_step/ahead.rs) by default, and `None` turns it off. `ReadAhead::START_TOKENS` is its last token. `Engine::read_ahead` sets another rule from the end of the next prompt on. The routes write what `Settings::ahead` needs, or more if `Options::guesses` says so. An engine whose kernels do not wait for the host reads nothing ahead and gives no slots to guesses. `Engine::guess_rooms` tells how many rooms there are now. `Engine::ahead` counts the guesses that began to be read, were refused for lack of a room, were used, and were still being read when their block asked, and the bytes read. The counters of the store keep an expert among the missing ones when a guess serves it.

`Engine::record_guesses` keeps the scores and the missing experts of each pass. [The development guide](compute/DEVELOPMENT.md#read-experts-ahead) has the commands that record them and count rules over them. The count takes every read as ended in time, so it is the most that a rule can avoid.

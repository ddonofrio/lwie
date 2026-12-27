# QWEN4-54 · Is a cycle shorter when the device has its commands before their turn?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on the M5 Pro, one sequence with the DFlash2 draft · **Opened.** 2026-12-24

## Reason

[Issue #123](https://github.com/ddonofrio/lwie/issues/123), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). A cycle has two handoffs, from the pass to the draft and from the draft to the pass. In each the host waits for the end of a command, works, and commits the next one, and the device has nothing to do.

## Explanation

| Field | Record |
| --- | --- |
| Observation | On Qwen4, Splash saved 0.25 to 0.27 ms a cycle by joining the draft to the pass in one command (4250b866, `docs/internals.md:3934-3954`). From commit to start it counts 106 to 151 µs, and a commit ahead that waited on an event saved only 5 to 49 µs (`docs/internals.md:2622-2633`) |
| Mechanism | The next command is committed while the one before runs, and its first kernel polls a cell in shared memory. The last kernel of each command rings a cell that the host polls. A handoff is then two stores and the host's own work. Competing explanation for a gain: other rows in the passes, which the control `f` excludes |
| Prediction | 0.25 to 0.4 ms less of about 19.5 ms a cycle. An estimate from Splash's figures, not a measurement |
| Limit of the gain | The time without work for the device in the control |
| Control | The same loop, with the same choice of rows (`f`) and with its own (`1x4`) |
| Inputs | The four prompts of issue #42, 1,024 tokens each |
| Invariants | The same trees give the same tokens. A gate that gives up leaves the state of a step that never ran. No command is left when a reply ends, fails or is dropped. Nothing polls while the caller has the tokens |
| Falsifier | The cycle is not shorter than that of `f` with the same trees, or the rate is lower than that of `1x4` |
| Measurement | `speculate --arms 1x4fr,1x4er` for the same trees, and `--arms 1x4,1x4e` for each with its own rows, ABBA. Time of a cycle, rate, rows of a pass, handoffs, commands lost, and processor time of the polling thread |
| Decision | On by default if the cycle is shorter and the rate is not lower. If a running command does not hear the host, the design falls back to acceptance on the GPU, Splash's way |

## Risks

- **The rows of a pass are paid for before the tree is known.** The pass is encoded while the draft runs, so it has all the rows of its size. Unused ones repeat the first. In the usual loop a pass has the rows of its tree. The rows that are added can cost more than the handoffs save. The size comes from the cycles before and from the copied guesses. Two encoded sizes, with the choice after the tree, would put the commit after the draft again, and a committed pass that nobody needs still runs. `filled` counts the added rows, so the run shows what a wrong size costs.
- **The gate uses a thread scope of Metal that has no public documentation.** The expert step uses it too. The gate also relies on kernels after it seeing what the host wrote before it opened. `Kernels::new` tests both on the machine and refuses the mode otherwise. The next section names what is at stake.
- **The host polls.** It sleeps for most of the usual time of a command first. The processor time is measured. A late waking leaves the device idle, which is the time that this change wants to save: `overslept` counts the drafts that had ended when the host woke, and `latest_ms` is the latest waking.

## What the host writes behind a gate

A stale read here gives wrong tokens and no error.

| Memory | How it is written | Who reads it |
| --- | --- | --- |
| The words of a gate: tables of the tree, tokens, plan of the recurrent step, kept rows, request of the draft | Atomic words in the mail of the gate, which its kernel copies | Kernels after the gate, from memory that the device wrote |
| The packed n-gram rows | Plain bytes, before the second gate of a pass opens | `NgramKernels::decode` |
| The rows that each row follows in the n-gram step | Plain words, before the first gate opens | The n-gram kernels |
| Missing experts | The expert step's own way, also without gates | The expert step |

The two plain ones are what the probe at the start imitates, once and on 64 KiB. `commands_before…` therefore compares whole replies with ordinary passes, with missing experts in every one, and it has to pass on the Mac before any timing counts.

## Evidence

- Code: [the cells](../../modules/apple-m5-pro/qwen4/compute/src/handoff.rs), [the pass](../../modules/apple-m5-pro/qwen4/compute/src/engine/device/ahead.rs) and [the cycle](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device/ahead.rs)
- [Explanation](../../modules/apple-m5-pro/qwen4/speculation.md#commands-before-their-turn)
- **Missing.** Every run on a device and every time.

## Checks without a device

The kernels ran as C++ on Linux, on a small made model, with a queue of their own so that they can wait for the host. This shows the order and the results of the commands. It shows nothing about speed or about what Metal lets a running command see.

| Test | Result |
| --- | --- |
| `handoff`: words written after the commit, a bell that rings before the command ends, a gate that gives up, two commands that take turns | Pass. The bound of the time failed once while other tests used every core |
| `verify a_pass_encoded_ahead_is_the_same_pass`: a tree, its commit and three passes after it, with gates that open, a pass that never looks and rows that never look | Equal bits to the pass encoded with its rows, when every pass writes the recurrent state. When rows wait, gates that give up leave the bits of gates that open |
| `draft_run a_request_can_come_after_its_command`: words after the encoding, and a run for nothing in between | Equal bits |
| `speculation_device a_reply_that_ends_early…`: `end` and a dropped reply after 0, 1 and 2 cycles | Pass. The session goes on like one of plain steps |
| `speculation_device a_stop_and_an_error…`: a stop token, and a guesser that fails at its first four requests | Pass. The engine serves the next reply |
| `speculation_device a_seed_repeats…`: the usual kernels, with gates that give up against gates that open | Pass, with 6 missing experts. The text, the rows and the kept rows are those of open gates. So are the missing experts, except where a pass gives up on its n-gram rows alone |
| `speculation_device commands_before…`: the text, rows and kept rows of `f`, when every pass writes the state, with missing experts, and once with guesses copied from the prompt | Pass, at temperature 0 and sampled, with every gate open and with each gate that gives up |

A pass ahead decides by its size whether it writes the recurrent state, and an ordinary pass by the depth of its tree. A row that waits rounds otherwise than one in the state ([when the state is written](../../modules/apple-m5-pro/qwen4/recurrent-step.md#when-the-state-is-written)). Equal bits are therefore asked for where every pass writes the state. With rows that wait, a token that is nearly tied can differ from the control, as between two trees of the ordinary loop.

The made model does not go on with tokens copied from a prompt that repeats, so here a pass ahead takes copied guesses and refuses them. None is kept. The tests of the loop without a device keep some.

## History

- 2026-12-24 · Opened with the hypothesis, the code and its tests on a CPU emulation of the kernels.
- 2026-12-25 · In the joined engine at 80b3e788, `a_seed_repeats_its_reply_when_gates_give_up` found a score 0.126 from that of plain steps, where 0.1 was allowed. The scalar reference, which takes the experts of the engine, names the cause. The commands before their turn, the same cycles without them, and the plain steps all agree with it: root mean squares of at most 1.1e-2 against a limit of 3e-2, and every choice of experts is the best of the engine's own scores. Cycles and plain steps round to BF16 in other ways, and nearly tied experts swap. The first swap is in block 1 at token 11, between scores that lie 1.5e-3 apart. With only those experts exchanged, the exact reference moves the scores of the last token by up to 0.25, and rounding alone moves them by up to 0.17. So plain steps are no measure for a pass of several rows. The tests of the loop now hold every kept row to the reference at the limit of `tests/verify.rs`. They also ask for equal bits between commands before and after their turn, and when gates give up.

## Next step

Ask for 25 minutes of the Mac mini: the device tests, then the four arms.

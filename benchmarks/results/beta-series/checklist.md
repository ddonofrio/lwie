# Is every improvement in the binary?

[Return to the index](README.md)

Go through this list on the frozen commit and its binary, **before** the long series. An earlier series of two days was lost because improvements were not merged, or merged and not on.

**Every row ends in one of two ways: on by default, or removed from the code with its figure in the issue.** A form that is in the code and off is a failed row. A row that is open stops the series, but for those of the last two tables.

## How to check a row

1. **Merged.** The commit that closed the issue is in the frozen one: `git merge-base --is-ancestor COMMIT FROZEN && echo in`.
2. **On.** Read the default in the place that the row names, at the frozen commit. A setting is on when an ordinary load takes it: the plugin sets nothing, no environment variable is set, and no benchmark arm is needed.
3. **In the binary.** The binary comes from that commit: `git -C WORK rev-parse HEAD` beside the build, a clean `git status`, and the digests in the [runbook](runbook.md#1-freeze-and-build). No file of an older build is in the folder.
4. **Removed.** `git grep` for the name of the form gives nothing outside of the journal, the notes and the reports. The issue has the figure and the independent review.

Three checks over the whole tree:

- Every name in `Forms::NAMES` (`qwen4/compute/src/prompt/forms.rs`) is in `Forms::BEST`.
- No `LWIE_` variable is set in the shell of the series: `env | grep '^LWIE_'` is empty.
- The only issues open beside those below are the post-beta ones.

## Open when this list was written, 2026-12-29

Write the result, the figure and the commit in the last column.

| Issue | Improvement | Where its default is | On, or removed with figure |
| --- | --- | --- | --- |
| [#63](https://github.com/ddonofrio/lwie/issues/63) | One read of the K/V caches for all rows: `ChunkedReader::Joint`, and the FP16 matrix reader in passes | `attention_dispatch.rs` and `plugin/src/metal.rs`, `apply`, of Qwen3.5 | |
| [#88](https://github.com/ddonofrio/lwie/issues/88) | The stage that moves first choices between pass sizes. A finding, no form of its own | [Its rule](../qwen4-verify-pass/README.md#which-stage-starts-it) | |
| [#91](https://github.com/ddonofrio/lwie/issues/91) | `Options::prime`, the experts of the last tokens kept in the store | `Options::default` in `qwen4/compute/src/prompt/mod.rs` | |
| [#159](https://github.com/ddonofrio/lwie/issues/159) | The process part of the memory plan, and a store that rests | `Parts::planned` in `qwen4/compute/src/memory.rs` | |
| [#162](https://github.com/ddonofrio/lwie/issues/162) | A kernel inside the product that feeds it, for passes of one row | Not written | |
| [#191](https://github.com/ddonofrio/lwie/issues/191) | `state_rounded`, and `state_blocks` with it | `Forms::BEST` | |
| [#194](https://github.com/ddonofrio/lwie/issues/194) | Both products of an expert in one dispatch in short prompts, `ExpertForm::joined` | `ExpertForm::BEST` | |
| [#214](https://github.com/ddonofrio/lwie/issues/214) | `state_joined` after 8,000 tokens. It is on, and harm turns it off there | `Forms::BEST` | |
| [#227](https://github.com/ddonofrio/lwie/issues/227) | The probe in the last group of a long prompt | `Probe::BEST` | |
| [#239](https://github.com/ddonofrio/lwie/issues/239) | FP16 rounding of long Qwen3.5 prompts. A finding, no form of its own | [PREFILL-07](../../../.agents/investigations/prefill-07.md) | |
| [#240](https://github.com/ddonofrio/lwie/issues/240) | `router_rounded` | `Forms::BEST` | |
| [#264](https://github.com/ddonofrio/lwie/issues/264) | More shared blocks in Qwen3.5 prompts under 90,000 tokens | `auto_shared_blocks` in `qwen3.5/compute/src/prefill.rs` | |
| [#267](https://github.com/ddonofrio/lwie/issues/267) | The recurrent step in less code at 2, 3 and 5 to 8 rows | `SHORT` in `qwen4/compute/src/recurrent.rs` | |
| [#294](https://github.com/ddonofrio/lwie/issues/294) | More accepted drafts in Qwen3.5 prose: a wider draft vocabulary, or a head that is fed | `DRAFT_ROWS` in `qwen3.5/plugin/src/metal.rs` | |
| [#295](https://github.com/ddonofrio/lwie/issues/295) | Kernel shapes of passes of 2 and 4 rows | The shape table in `qwen3.5/compute/src/spec_q8.rs` | |

## Code that is off, with no issue of its own

Each needs its figure, and the independent review before it goes.

| Code | Issue of origin | On, or removed with figure |
| --- | --- | --- |
| Guesses in the expert step of a reply. Not `prompt::Guess`, which is on | [#107](https://github.com/ddonofrio/lwie/issues/107) | |
| `Forms::FOUR_LISTS` | [#177](https://github.com/ddonofrio/lwie/issues/177) | |
| `Forms::STATE_PAIRS` | [#172](https://github.com/ddonofrio/lwie/issues/172) | |
| `Conversion::Later` and `Chaining::Always` | [QWEN4-36](../../../.agents/investigations/qwen4-36.md) | |
| `examples/second_opinion.rs` | [#144](https://github.com/ddonofrio/lwie/issues/144) | |

## Settled before 2026-12-29

Read at `95430c05`. Read the default again at the frozen commit, because a later merge can turn one off.

| Issue | Improvement | State | Where |
| --- | --- | --- | --- |
| [#124](https://github.com/ddonofrio/lwie/issues/124) | Run the draft only when it pays | Never in the code: every rule loses 0% to 10% in the replay | Issue |
| [#138](https://github.com/ddonofrio/lwie/issues/138) | The lower price of a second child | On | `beside` in `qwen4/compute/src/speculation/pace.rs` |
| [#141](https://github.com/ddonofrio/lwie/issues/141) | The draft's short list | On when sampling, off at temperature 0 | `DFlash::new` in `qwen4/compute/src/speculation/device.rs` |
| [#122](https://github.com/ddonofrio/lwie/issues/122) | Copied guesses | On, from 3 repeated tokens | `LOOKUP` in `qwen4/plugin/src/lib.rs` |
| [#97](https://github.com/ddonofrio/lwie/issues/97) | Head rows skipped by a bound | On | `Scored::Reachable` in `qwen4/compute/src/engine/device.rs` |
| [#94](https://github.com/ddonofrio/lwie/issues/94) | Resume after a shared prefix | On | `prefix::COPIES` in `qwen4/plugin/src/lib.rs` |
| [#241](https://github.com/ddonofrio/lwie/issues/241) | The embedding and the draft's tables stay in their files | On | `stream_embedding` and `stream_draft` in `qwen4/plugin/src/lib.rs` |
| [#131](https://github.com/ddonofrio/lwie/issues/131) | The store filled by the uses of earlier replies | On | `expert_uses` in `qwen4/plugin/src/lib.rs` |
| [#172](https://github.com/ddonofrio/lwie/issues/172), [#175](https://github.com/ddonofrio/lwie/issues/175), [#177](https://github.com/ddonofrio/lwie/issues/177), [#211](https://github.com/ddonofrio/lwie/issues/211) | The prompt's joined state, mixes, attention tiles and shared router | On | `Forms::BEST` |
| [#201](https://github.com/ddonofrio/lwie/issues/201) | The n-gram rows of a new prompt first | On | `rows_first` and `rows_early` in `Options::default` |
| [#259](https://github.com/ddonofrio/lwie/issues/259) | The first token from the prompt pass | On | `answer` in `Options::default` |
| [#271](https://github.com/ddonofrio/lwie/issues/271) | A prompt works inside the store | On | `inside` in `Options::default` |
| [#274](https://github.com/ddonofrio/lwie/issues/274) | Likely experts read ahead in short prompts | On | `Guess::BEST` in `Options::default` |
| [#223](https://github.com/ddonofrio/lwie/issues/223), [#229](https://github.com/ddonofrio/lwie/issues/229) | Matrix units in the joint passes of Qwen3.5 | On for the M5 Pro | `set_matrix_products` in `qwen3.5/compute/src/native_model.rs` |
| [#209](https://github.com/ddonofrio/lwie/issues/209) | The fan held while the model works | On, if the helper of this exact build is installed | [`lwie-fan`](../../../fan/README.md) |

The rest of the closed improvements of [#290](https://github.com/ddonofrio/lwie/issues/290) and #41 have no switch: they are in the code or not. Step 1 above covers them, with `git log FROZEN` beside the merge of each issue.

## Close with the series, and do not stop it

| Issue | What closes it |
| --- | --- |
| [#283](https://github.com/ddonofrio/lwie/issues/283) | The Qwen3.5 report |
| [#95](https://github.com/ddonofrio/lwie/issues/95), [#41](https://github.com/ddonofrio/lwie/issues/41), [#54](https://github.com/ddonofrio/lwie/issues/54) | The Qwen4 report |
| [#290](https://github.com/ddonofrio/lwie/issues/290) | Both reports, with no point lost |
| [#137](https://github.com/ddonofrio/lwie/issues/137) | Its last part, the figures of the final report in the guide |

[#305](https://github.com/ddonofrio/lwie/issues/305), the functional test with an agent, runs before the freeze and has to pass.

## After the beta

[#142](https://github.com/ddonofrio/lwie/issues/142), [#165](https://github.com/ddonofrio/lwie/issues/165), [#187](https://github.com/ddonofrio/lwie/issues/187), [#299](https://github.com/ddonofrio/lwie/issues/299) and [#301](https://github.com/ddonofrio/lwie/issues/301). They have no code in main.

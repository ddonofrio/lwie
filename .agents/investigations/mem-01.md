# MEM-01 · Leave the token table out of the GPU's wired memory

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro · **Opened.** 2026-12-26

## Reason

LWIE holds 0.7 GiB more wired memory than llama.cpp with the same model and context. [Issue #226](https://github.com/ddonofrio/lwie/issues/226) gives the measurement.

## Explanation

**Cause, read in both engines.** llama.cpp leaves `token_embd.weight` (1,031 MiB) mapped from the file for the CPU. LWIE loads it into a Metal buffer. A command wires every buffer that it binds, whole, so one row of 4,352 bytes costs the whole table.

**Forms considered.**

| Form | Wired memory, calculated | Decision |
| --- | --- | --- |
| The GPU reads the mapped file through a buffer without a copy | The same as today: the command wires the whole buffer | Kept only for tokens without a resident row |
| The CPU writes the rows of each command | 1,031 MiB less | A draft exists only on the GPU, so a chain of four drafts would stop for the CPU between them |
| Resident rows: the ones that the session has read, with the GPU's own kernels | 894 MiB less | Implemented |

**Implemented form.** The [table](../../modules/apple-m5-pro/qwen3.5/compute/src/embedding_table.rs) stays mapped. A resident buffer holds up to 32,768 rows: the first 16,384 IDs from the load on, and each further token at its first use. Prompt and pass kernels are unchanged and take the resident row in place of the token ID. A drafted token comes from the per-request draft vocabulary, whose tokens are all held, and `lwie_mtp_embed_held` finds its row in a list of 1 MiB. The drafts that eight sequences make together ([SPEC-04](spec-04.md)) take their rows in the same way. A window that drafts over the full vocabulary reads the resident rows as well. When a draft chooses a token without one, the host adds the row after the command and repeats the drafts that follow it, for each sequence whose own command lacked it. The mapped table is bound for a session above 32,768 distinct tokens. A new request with one sequence starts again with the first rows once 24,576 are held. Several sequences share the rows, so theirs wait until a token finds no room. A draft list that began before a trim may name tokens without a row, so its drafts are repeated in the same way.

**Risks to measure.** The page faults of the first use of a rare token, the first command that binds the mapped table, and the draft's extra read of the row list. Also whether the table's pages stay wired after the command that binds it, and the load and first prompt with a cold file.

**Measured on 2026-12-28.** One process of two visits for each row, wired memory of the whole Mac sampled every 0.2 s while the reply is written, in GiB: held (peak). The llama.cpp values are those of [STOCK-03](stock-03.md).

| Prompt | LWIE before | Resident rows | llama.cpp |
| --- | ---: | ---: | ---: |
| 10,000 tokens | 13.26 (13.49) | 12.30 (12.63) | 12.58 (12.73) |
| 10,000 tokens, MTP | 14.09 to 14.20 (14.54) | 13.27 to 13.29 (13.40) | 13.67 (13.73) |
| 50,000 tokens | 13.27 | 12.39 (12.74) | 12.62 (12.67) |

- Replies are equal, and the four device checks pass with equal bits.
- Speed at 10,000 tokens with MTP is level, over four visits a side: the reply takes 11.745 s against 11.706 and the prompt 7.134 against 7.174.
- **Peaks.** They fall in the first 1.1 s of the reply, when the prompt's work space is still wired. [MEM-02](mem-02.md) removes that work space.
- **Full vocabulary.** Prose with MTP held 13.29 but rose to 14.30 for 3 to 5 s, two or three times in a reply, because those windows bound the mapped table. The repeated drafts above replace that. A second run on the same day held 13.30 with one peak of 13.40 over two replies of 1,024 tokens, against 13.67 for llama.cpp with code. The replies take 28.03 and 27.51 s, against 27.97 and 27.65 before the repair: level.
- **A prompt of 17,000 different rare tokens** took 13.19 s with the mapped table and 12.10 with the resident one, once each and without the steady testbed. Each new token reads its row from the file at its first use. One of 1,500 took 1.24 against 1.20, and 3,000 tokens of code were level.

## Evidence

- [Tests of the resident rows](../../modules/apple-m5-pro/qwen3.5/compute/src/embedding_table.rs) run on every platform.
- [Device check](../../modules/apple-m5-pro/qwen3.5/compute/src/table_check.rs): the bits of the hidden state, the reply, the passes and the drafts against the table in resident memory, with code, rare tokens, 17,000 distinct tokens and a trim. A second check drafts after a restored prefix whose restore trims the rows. A [third](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences_speculate_check.rs) drops the rows of the tokens that two sequences draft and compares the repeated drafts.
- **Missing.** A cold file, and a timing of many rare tokens under the testbed.

## History

- 2026-12-26 · Opened and implemented. The Rust code type-checks for the Mac and the shared tests pass.
- 2026-12-28 · Joined with the wide passes of eight sequences, whose grouped drafts now read the resident rows too. The turn on the Mac is cut to what decides the change.
- 2026-12-28 · Measured on the Mac. The windows over the full vocabulary now read the resident rows.
- 2026-12-28 · Review found two cases with several sequences where a draft kept the wrong row, at the cost of accepted drafts only. Both are repaired.
- 2026-12-28 · The device checks pass and prose holds less memory at the same speed. Confirmed.

## Next step

None for the change. Time a cold file and a prompt with many rare tokens if a real workload shows a loss.

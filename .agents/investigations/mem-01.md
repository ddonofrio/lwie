# MEM-01 · Leave the token table out of the GPU's wired memory

**Status.** Open · **Stage.** Implemented, device test pending · **Scope.** Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro · **Opened.** 2026-12-26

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

**Implemented form.** The [table](../../modules/apple-m5-pro/qwen3.5/compute/src/embedding_table.rs) stays mapped. A resident buffer holds up to 32,768 rows: the first 16,384 IDs from the load on, and each further token at its first use. Prompt and pass kernels are unchanged and take the resident row in place of the token ID. A drafted token comes from the per-request draft vocabulary, whose tokens are all held, and `lwie_mtp_embed_held` finds its row in a list of 1 MiB. The drafts that eight sequences make together ([SPEC-04](spec-04.md)) take their rows in the same way. The mapped table is bound for a window that drafts over the full vocabulary and for a session above 32,768 distinct tokens. A new request with one sequence starts again with the first rows once 24,576 are held. Several sequences share the rows, so theirs wait until a token finds no room. A draft list that began before a trim reads the mapped table until its next request.

**Risks to measure.** The page faults of the first use of a rare token, the first command that binds the mapped table, and the draft's extra read of the row list. Also whether the table's pages stay wired after the command that binds it, and the load and first prompt with a cold file.

**Passing peaks.** In [STOCK-03](stock-03.md) the wired memory of LWIE rises up to 0.3 GiB above its held value in some requests while it generates. Its samples were not kept. The next run keeps them with the times of each request, to place the peak. Hypothesis, unverified: the scratch of the prompt stays wired for a moment after its last command.

## Evidence

- [Tests of the resident rows](../../modules/apple-m5-pro/qwen3.5/compute/src/embedding_table.rs) run on every platform.
- [Device check](../../modules/apple-m5-pro/qwen3.5/compute/src/table_check.rs): the bits of the hidden state, the reply, the passes and the drafts against the table in resident memory, with code, rare tokens, 17,000 distinct tokens and a trim. A second check drafts after a restored prefix whose restore trims the rows.
- **Missing.** Every run on the Mac.

## History

- 2026-12-26 · Opened and implemented. The Rust code type-checks for the Mac and the shared tests pass.
- 2026-12-28 · Joined with the wide passes of eight sequences, whose grouped drafts now read the resident rows too. The turn on the Mac is cut to what decides the change.

## Next step

Run the device checks, then one request of 10,000 tokens with MTP on this version and on main, two processes each in mirrored order. One process without MTP adds its memory. That gives the wired memory and the speed of prompts and replies. A cold file and the time after many rare tokens stay open unless the device check shows a loss.

# Fill passes of up to thirty-two rows with the drafts of two to eight requests of Qwen3.5

Date: 2026-12-28

Generation of four requests with MTP and of eight without it was level with llama.cpp. [SPEC-05](../investigations/spec-05.md) has the runs.

- **Joint passes hold sixteen columns in a session of two sequences and thirty-two from three on**, in the matrix units. `LWIE_SPEC_COLUMNS` sets 8, 16 or 32.
- **The plan of a pass counts the rounds of the prediction head.** One round drafts a token for every request, so equal requests get equally long drafts.
- **The trunk's products read positions in FP16 that one dispatch rounds** before each group of products, in place of a conversion in every threadgroup.
- **A joint pass uses a concurrent encoder**, so the work that each request does on its own state overlaps. A host test looks for a barrier between any two dispatches that share what one writes. Pairs without drafts, sampling and the deferred rollback keep the serial encoder.
- **Two live requests stay in exact passes while their drafts are often wrong**, as in prose, because wide passes were 4% slower there.
- **Validation.** On the Mac two and four requests of 10,000 tokens with MTP generate at about 227 and 353 tokens/s against 112.6 and 122.6 for llama.cpp, and eight without MTP at 166.3 against 155.0. Every token equals the reference.

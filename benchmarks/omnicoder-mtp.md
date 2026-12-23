# OmniCoder with the Qwen3.5 prediction head

**OmniCoder-9B Q8_0 determines every output token.** Multi-token prediction (MTP) uses an extra block from Qwen3.5-9B Q8_0 to propose continuations. OmniCoder evaluates the proposals. Only the matching prefix counts as accepted drafts. The model profile, tokenizer, chat template, embeddings, final projection, decoding settings and stopping rules belong to OmniCoder throughout the comparison.

## Which files to use

| Artifact | Role | Tensors | File size in bytes |
| --- | --- | ---: | ---: |
| `omnicoder-9b-q8_0.gguf` | Target weights and tokenizer in both ordinary paths and the LWIE MTP path | 427 | 9,527,501,120 |
| `Qwen3.5-9B-Q8_0.gguf` from `unsloth/Qwen3.5-9B-MTP-GGUF` | Source of the extra `blk.32.*` tensors | 442 | 9,786,061,152 |
| `nextn-only.gguf` | Standalone copy of the prediction block for LWIE | 15 | 258,558,976 |
| `omnicoder-mtp.gguf` | Original OmniCoder tensors plus the prediction block for stock llama.cpp | 442 | 9,786,060,032 |

The local file name of the target may also be `omnicoder.gguf`. Match the complete SHA-256 digest. The head contains **258,557,952 bytes of tensor data**. The standalone file adds 1,024 bytes of header, directory and alignment.

### LWIE

Open the target with the OmniCoder profile. The [head reader](../modules/apple-m5-pro/qwen3.5/compute/src/mtp.rs) binds the 15 named tensors by shape and type. [MtpHead::load](../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs) can read those tensors from the standalone head or from the full Qwen file. It allocates the extra block, its cache and scratch space against the resident target's device budget. The target supplies the embedding and output matrices. The [preparation script](../scripts/prediction_head.py) writes the standalone head beside the target, where the [standard module](../modules/apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) loads it by default. A session retains a single target model. A full Qwen model load would be a different experiment.

### Stock llama.cpp

Use `omnicoder-mtp.gguf` for the MTP arm. Its directory lists the original 427 payloads plus the 15 head payloads. Its metadata changes `qwen35.block_count` from 32 to 33 and adds `qwen35.nextn_predict_layers = 1`. All other metadata fields retain the target's encoded values. The GGUF file digest changes with the directory and added block. Record both that digest and the original target digest. Select the stock `draft-mtp` path and verify that it actually proposes tokens.

## What was verified

On 21 December 2026 a streaming comparison of the four local GGUF v3 files checked each tensor by exact name, ordered dimensions, type, byte count and SHA-256 of its payload. The [identity record](results/omnicoder-mtp-identity.json) contains the file digests, tensor directory with per-payload digests, and tokenizer fingerprints. The combined file matched **all 427** OmniCoder tensors. Its 15 additional tensors matched both the donor and the standalone head.

The two original models share 398 of the 427 target payloads. The other 29 are F32 vectors. Both use the same token table, token types, merges, tokenizer model, pre-tokenizer and end-of-generation ID. Their chat templates and padding IDs differ. The combined file preserves OmniCoder's values, including its template. These distinctions make the head and the choice of target independent.

## Verify another copy

1. Run `shasum -a 256` on each file and compare the results with the [record](results/omnicoder-mtp-identity.json). A match identifies the complete file, including its metadata.
2. For a repacked file, read the GGUF v3 tensor table. Round the end of the directory up to the declared alignment, 32 bytes by default. Add each tensor's relative offset to this base. Hash exactly the payload bytes. For F32 count four bytes per element. For Q8_0 count 34 bytes per block of 32 elements. Keep alignment padding outside these hashes.
3. Match each target entry by name, shape, type, length and digest. Require the exact 15 entries of the head and verify its two metadata fields. For token metadata hash each encoded value from its four-byte little-endian type tag through its final byte. Include array headers and string lengths.
4. Record the engine revision, target, head, container, effective draft depth, proposal counters and output replay. Qualify runtime performance only after verification of every output ID and decoded byte under the [benchmark protocol](README.md#compare-matched-rounds).

## Scope of the evidence

The 18 December implementation used LWIE's head reader with the full Qwen file and stock llama.cpp b13368 with the combined file. That LWIE run also allowed suffix lookup. The stock run selected its draft length per case. These observations establish how to supply the weights. The standard measurement calls for MTP alone, four draft tokens per full step, and separate counts for accepted drafts, corrections and bonus tokens. Report new measurements under their own protocol and keep file identity, adapter support and measured performance as separate checks.

## Measure four-token proposals

The standard module serves the adaptive loop, which also proposes repeated text and chooses its draft length. The benchmark-only module build adds the fixed-depth path for this protocol. From the project root build the [public SDK adapter](../sdk/examples/benchmark.rs) and [native module](../modules/apple-m5-pro/qwen3.5/plugin/README.md) together.

```sh
cargo build --locked --release --features lwie-module-qwen35/bench-mtp \
  -p lwie-module-qwen35 -p lwie --example benchmark --lib
```

Use the [stock build command](README.md#native-adapters) with the matching `libllama-common` shared library. Both arms keep the target in the model field. Pin `mtp_head` to `off` in the plain LWIE arm. For the enabled arms set `mtp` to true and `draft_depth` to 4. Pin the path and SHA-256 of `nextn-only.gguf` in the LWIE arm's `draft_model` field. In the stock arm pin `omnicoder-mtp.gguf` there. Each process loads one target. The stock [draft adapter](adapters/mtp.hpp) opens the combined file once, requests the built-in head and uses stock sequence rollback. LWIE [verifies each proposal](../modules/apple-m5-pro/qwen3.5/compute/src/fixed_mtp.rs) using its existing greedy pass, automatic prompt policy and context vocabulary with a 16,384-row prefix.

The first emitted ID is the target's anchor. Each step submits four drafts or the remaining output budget, whichever is smaller. A fully accepted step can emit one additional target token. At the first disagreement the target supplies a correction. The ledger records both categories separately. Recompute the remaining budget after each step. For example, with three output slots left, a correction at the first position leaves two slots for another proposal. A bonus uses one available slot after a fully accepted proposal. Verify that accepted drafts plus additional tokens and corrections equal the output count after the anchor. Include rollback and catch-up in the cost of the submission that performs them. For the final LWIE step charge the final state update to verification.

The benchmark feature leaves the ordinary module build and model profile intact. A short native check using 18 input IDs and 16 output IDs exercised both visits with each engine. Both MTP paths proposed 29 drafts and accepted eight in each visit. All 16 IDs and decoded bytes matched ordinary greedy output. This fixture verifies execution and counting only.

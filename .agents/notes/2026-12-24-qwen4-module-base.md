# Create the Qwen4 module with its reader and binder

[Issue #46](https://github.com/ddonofrio/lwie/issues/46) asked for the base of the [Qwen4 module](../../modules/apple-m5-pro/qwen4/README.md): its place in the repository, a reader for the two-part file, a binder that accepts exactly the supported tensors, and a probe. It has no kernel and no inference.

The [reader](../../modules/apple-m5-pro/qwen4/compute/src/gguf.rs) takes the path of the first file and finds the second by its name. The [binder](../../modules/apple-m5-pro/qwen4/compute/src/qwen4.rs) checks 912 tensors and 32 fixed keys, and returns the trunk and the prediction block as separate groups. The [module](../../modules/apple-m5-pro/qwen4/plugin/README.md) describes itself and probes a file. It refuses execution in `validate`, before the SDK releases the resident model.

The [scalar decoders](2026-12-23-qwen4-decoders.md) joined the library. The reader takes each block size from them, their tests import the crate, and their block table moved to the [compute guide](../../modules/apple-m5-pro/qwen4/compute/README.md#block-formats).

## Evidence for the tensor table

The table comes from the issue. Three sizes recorded from the real files agree with it.

| Quantity | From the table | From the real files |
| --- | ---: | ---: |
| Tensors | 912 | 912 |
| Second file, with its header | 11,520,258,240 bytes | 11,520,258,240 bytes |
| Prediction block | 566 MiB | 566 MiB |

The tensors of the first file take 20,505,275,904 bytes and leave 11.0 MB of the file for its header, which holds the tokenizer. The tensor names, their shapes and the element types of the arrays agree with `qwen4exp.cpp` and `gguf_writer.py` in llama.cpp at `7b923e60af99239b876f33c192b736623ab573cf`.

## Validation and open work

The tests write synthetic headers and pass on Linux. The pull request records the macOS run.

## The real file corrected the type codes

The first pushed version gave Q5_K and Q6_K the codes 14 and 15. The fixture repeated the mistake, so every synthetic test passed. [The header check](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#check-the-real-file) on the Mac mini found it at once: the real file stores 13 and 14, as `enum ggml_type` in llama.cpp says. A test now fixes the nine codes, and the fixture holds the arrays of the real file.

The header also settled two questions of the review. The indexer projections of block 40 are BF16, as the table says. The n-gram multipliers are unsigned 64-bit integers and the compress ratios are signed 32-bit integers, none of them negative.

The corrected program then bound the real file: all 912 tensors match, and the first file's data starts at byte 11,006,560, the size that the table left for the header.

| Record | SHA-256 |
| --- | --- |
| Directory listing, 912 lines | `390bf99f48f38e920d16b84eb8cdf6c1e1b2b1f98c7359e3f7fcc25641462c3a` |
| Header fingerprint of the first file, bytes 0 to 11,006,559 | `bf29c0ed4c61b48f292a4892e6a788cdc146279f247cbddab51aadf2714910eb` |

The synthetic model of the tests prints the same listing, byte for byte. The check read headers only, on the Mac mini, at commit d52416b.

The 16 heads of the n-gram hash cover 160,003,086 rows, and the table has 160,003,584. The 498 extra rows round the count up to a multiple of 512. The loader of llama.cpp says that its converter pads the table (`qwen4exp.cpp`), so no hash reaches those rows.

The decoders report a non-finite block scale without the tensor's name. The code that reads weights in [issue #48](https://github.com/ddonofrio/lwie/issues/48) adds it.

## Toolchain

CI uses a newer stable Clippy than the first local run, and it asked for `as_chunks` where the decoders and their test split slices by a constant size. The values stay equal to the reference, bit for bit.

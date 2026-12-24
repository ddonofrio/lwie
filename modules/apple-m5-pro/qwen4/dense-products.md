# The dense products of a pass

[Back to the module](README.md) · Journal entry [QWEN4-31](../../../.agents/investigations/qwen4-31.md) · [Issue #79](https://github.com/ddonofrio/lwie/issues/79)

[The kernels](compute/src/dense_product.metal) multiply a stored matrix by the 1 to 16 rows of a pass. **Nothing here is measured on the Mac yet.** The choice for each shape is a prediction until then.

## Use

[`DenseProducts`](compute/src/dense_product.rs) compiles the kernels for a set of shapes and picks one for the rows of each pass.

1. `prepare` rewrites the matrices in the [arranged order](compute/src/dense_product/arrange.rs), once after the load and before any command. It keeps the size of each matrix. It also marks their views, so a second call changes nothing and a product refuses a matrix in the wrong order. Other kernels have to ask: one that reads the order of the file, such as an expert pass over the shared expert, checks that `View::arranged` is not `Some(true)`.
2. `encode` multiplies rows of f32 and writes rows of f32. The outputs have the order of the tensor's rows.
3. `encode_add` adds each output into the four streams of its row, times the weight of each stream. The output matrices of a block end so.

Rows start at a multiple of 16 bytes, and a view can hold more than the product reads: the stride of a row is free. Neither call adds a barrier.

## The matrices

| Product | Format | Inputs to outputs | In a pass |
| --- | --- | --- | ---: |
| Stream mix, down with the inject rows | Q8_0 | 8,192 to 260 | 80 |
| Stream mix, up | Q6_K | 256 to 8,192 | 80 |
| Recurrent queries, keys, values and gate | Q5_K | 2,048 to 12,288 | 30 |
| Recurrent beta and alpha | Q8_0 | 2,048 to 64 | 30 |
| Recurrent and attention output | Q8_0 | 4,096 to 2,048 | 40 |
| Attention queries with their gates | Q8_0 | 2,048 to 8,192 | 10 |
| Attention keys and values, shared expert gate and up | Q8_0 | 2,048 to 512 | 100 |
| Shared expert down | Q8_0 | 512 to 2,048 | 40 |
| Index queries, index keys | BF16 | 2,048 to 512 and 128 | 10 each |
| Router | F32 | 2,048 to 256 | 40 |
| Output mix, down and up | Q8_0 | 8,192 to 256, 256 to 8,192 | 1 each |
| Head | Q6_K | 2,048 to 248,320 | 1 |

## The mixes

[`StreamMixes`](compute/src/stream_mix.rs) runs a mix in two dispatches, [designed in issue #80](https://github.com/ddonofrio/lwie/issues/80) and not measured yet either ([QWEN4-32](../../../.agents/investigations/qwen4-32.md)).

1. `encode_down` reads the four streams of each row. It leaves the low-rank rows, the stream weights and the scale of each stream in a `Scratch`.
2. `encode_up` reads the scratch and the same streams, and writes the mixed row of 2,048 values.

The second waits for the first, so put a barrier between them. The product that ends the block takes the stream weights with `encode_add`. All mixes of a pass can share one scratch, because the add runs before the next mix. The output mix writes no weights.

## Correctness

Rows that stay in f32 have a limit of 1e-5 for the largest error over the root mean square of the outputs of its row. The matrix units take rows in BF16 and weights in FP16. The root mean square of their error has a limit of 5e-3, the measure and the limit of issue #52, and no error may pass ten times that.

**The values of a row depend on the number of rows in its pass.** One and two rows go through registers, and more rows go through the matrix units with that rounding. So a row of a tree has the bits of its plain step only while both passes use the same choice, even when the kernels after these products keep the bits. Speculation can therefore change a text where two tokens are nearly tied. A fidelity run has to use the mix of passes that the engine runs in service, since plain steps alone never reach the rounded products. The timing decides from how many rows each shape uses the matrix units, and they stay off where they do not win.

On a GPU other than the M5 Pro's, `DenseProducts` keeps every pass in registers, and the test of the matrix units says that it was skipped. No kernel falls back to a smaller group: a GPU that refuses 256 threads gives an error.

Commands are in [the development guide](compute/DEVELOPMENT.md#check-a-kernel-on-the-real-model).

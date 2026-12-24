# Add the attention of Qwen4 over int8 keys and values

[Issue #82](https://github.com/ddonofrio/lwie/issues/82) asked for the attention of the ten attention blocks while every token is attended, for the rows of a tree.

[The kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention.metal) store the rows of a pass, attend to them and keep the path that the host accepts. [The note](../../modules/apple-m5-pro/qwen4/attention.md) holds the layout and the choices. The four products of the inputs and the output product belong to issue #79, and the choice of 512 blocks past 2,051 tokens to issue #92.

The reference gained `Reference::attention_with_stored`, which also gives the keys and values that it stored, and `Reference::multiply` became public. Both serve the stage check.

## Decisions

- **Matrix units for several rows.** In registers each further row reads the history again. The matrix units take 16 queries of two rows at once, from the int8 codes. The price is BF16 queries and weights, which the design allows within 5e-3.
- **Registers stay** for one row up to 1,024 tokens, and for two to four rows with a short history, where they are faster.
- **The limit in registers** is 1e-5 for the root mean square and 1e-4 for the largest error. The ticket asked 1e-5 of the largest. The f32 reference itself is farther than that from rows in f64, and farther than the kernel.

## Validation and open work

On an M5 Pro the tests on synthetic rows pass, and so do the checks on the real model with 29 and 2,040 tokens. The checks with zeros and with the values of the wrong token fail, as they have to. The virtual GPU of the CI has no matrix units, so only the forms in registers run there.

[QWEN4-34](../investigations/qwen4-34.md) holds the times. The exact lengths where two forms cross are still to be timed.

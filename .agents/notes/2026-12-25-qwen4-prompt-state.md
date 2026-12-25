# Read the recurrent state of a Qwen4 prompt in BF16

Date: 2026-12-25

The recurrent state took 231 ms of the first 4,096 tokens of a prompt, and Splash's kernels take 79 ms over the same rows ([issue #172](https://github.com/ddonofrio/lwie/issues/172)). A new form, `state_rounded`, takes 88 ms. It is off, so a prompt runs with its defaults as before ([QWEN4-76](../investigations/qwen4-76.md)).

- **What gains is half the bytes.** The form works on blocks of 16 rows in the matrix units, and keeps keys, values, output rows and the products of a chunk in BF16. The first token comes 6% sooner at 4,000 and at 32,000 tokens.
- **It is off because it rounds more.** Its replies pass the fidelity gate after about 1,000, 8,000 and 32,000 tokens. The maintainer decides whether it becomes the default.
- **It keeps the test limit of the other forms**, 2e-2 for the whole pass, with the reference on the experts that the form took. A new test holds each mixer alone to 6e-3.
- **A chunk may end at any multiple of 64 rows** and leaves the same bits, which the copies of [issue #94](https://github.com/ddonofrio/lwie/issues/94) need.

Validation: the tests of the prompt on the Mac mini, and Clippy on Linux and for the Mac target. Open work: the scan is 4.3 ms a chunk behind Splash's, for a cause that is not known.

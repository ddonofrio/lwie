# Read the recurrent state of a Qwen4 prompt in BF16

Date: 2026-12-25

The recurrent state took 231 ms of the first 4,096 tokens of a prompt, and Splash's kernels take 79 ms over the same rows ([issue #172](https://github.com/ddonofrio/lwie/issues/172)). A new form, `state_rounded`, takes 88 ms. It is off, so a prompt runs with its defaults as before ([QWEN4-76](../investigations/qwen4-76.md)).

- **What gains is half the bytes.** The form works on blocks of 16 rows in the matrix units, and keeps keys, values, output rows and the products of a chunk in BF16. The first token comes 6% sooner at 4,000 and at 32,000 tokens.
- **It is off because it rounds more.** It passes the fidelity gate after texts of about 1,000 tokens. The gate after 8,000 and 32,000 tokens is open, and the maintainer decides whether it becomes the default.
- **Its test has limits of its own.** Rounding alone moves the largest value of a whole pass by up to 0.96, so the test holds the token in the middle and the worst token. Another test holds each mixer alone to 6e-3. The limits of the other forms are unchanged.
- **A chunk may end at any multiple of 64 rows** and leaves the same bits, which the copies of [issue #94](https://github.com/ddonofrio/lwie/issues/94) need.

Validation: the tests of the prompt on the Mac mini, and Clippy on Linux and for the Mac target. Open work: the scan is 4.3 ms a chunk behind Splash's, for a cause that is not known.

# Give the device each command of a Qwen4 cycle before its turn

[Issue #123](https://github.com/ddonofrio/lwie/issues/123) asked for a cycle without command handoffs. `Joined::ahead` is an option of [the speculation loop](../../modules/apple-m5-pro/qwen4/speculation.md#commands-before-their-turn), off by default. [QWEN4-54](../investigations/qwen4-54.md) holds the hypothesis, the protocol and the checks.

## Decisions

- **A gate at the start of a command, in place of one long command.** Metal takes a command as a whole, so a command that the host adds to does not exist. A committed command whose first kernel waits comes closest.
- **The kernel alone decides whether a gate was open.** The host asks for its answer and never assumes one. A late host then costs time and changes nothing.
- **Closed and open words lead through the same dispatches.** A run for nothing reads valid places and stores nothing that counts, so no dispatch needs a condition.
- **The pass is committed after the draft's gate has answered, and the draft after the pass's gate is open.** The rows that wait for their commit cannot be lost, and the device never holds two closed gates.
- **A pass has a fixed number of rows.** The number of rows picks the kernels, and the tree is not known when the pass is encoded. Unused rows repeat the first one, and the choice of rows counts their cost.
- **The caller's time costs no polling.** The next pass is encoded before the tokens are given away, and committed after the caller asks for more.
- **`DFlash` has a constructor** and fixes the vocabulary of its run when the first draft is encoded. A guess that does not fit gives the run up and encodes another.

## Validation

See the checks in [QWEN4-54](../investigations/qwen4-54.md#checks-without-a-device).

## Open work

No device has run it. The time of a cycle, the rows that a pass has more and the processor time decide whether it becomes the default.

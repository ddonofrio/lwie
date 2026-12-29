# Run both products of a Qwen4 expert in one dispatch

Issue [#194](https://github.com/ddonofrio/lwie/issues/194), investigation [QWEN4-103](../investigations/qwen4-103.md).

## Change

- `ExpertForm::joined` gives a tile of the routed experts one threadgroup for both products, with the bits of the two dispatches. It is off, and its kernel compiles only when it is chosen, so the served prompt is unchanged.
- The service test compares lengths itself in place of `zip(strict=True)`, which needs Python 3.10. The development guide promises 3.9.

## Checks

The names of the form have a unit test. The device test compares its bits with those of the served form, and passed on the M5 Pro. No time is measured.

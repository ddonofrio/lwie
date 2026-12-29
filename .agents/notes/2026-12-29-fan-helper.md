# Hold the fan while the model works

Issue [#209](https://github.com/ddonofrio/lwie/issues/209).

## Problem

Under sustained work the GPU gets hot before macOS raises the fan, and slows down. Until now only the benchmarks held the fan.

## Change

- [`lwie-fan`](../../fan/README.md) is a helper for launchd that holds the fan at its maximum while a connection is open. `install` and `remove` are explicit steps.
- [`lwied`](../../daemon/src/fan.rs) opens that connection when a request starts and closes it two minutes after the last one. The policy `fan.hold` is on by default. `lwie status` and the log name the state and its reason.

## Decisions

[FAN-01](../investigations/fan-01.md) has the settings, the interfaces and the reasons. The interface takes no value, the caller is checked by user and by signature, and a fan that another program sets is left alone.

## Validation

Tests with fans of the test cover several holders, a refusal, a battery, a sleep, a change by another program and a dead helper. The service test covers the start and the end of the hold, the switch, a missing helper and a killed daemon. **Open:** the installed helper on the Mac, a restart, a sleep, and the gain through the service.

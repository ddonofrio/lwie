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

Tests with fans of the test cover several holders, a refusal, a battery, a sleep, a change by another program and a dead helper. The service test covers the start and the end of the hold, the switch, a missing helper and a killed daemon. 

On the Mac mini with M5 Pro the helper ran as root in the foreground, with OmniCoder behind `lwied`. The fan took its maximum 0.3 s after a request, passed 4,800 rpm after 1.5 s, and went back 120 s after the last reply. It also went back after `kill -9` of `lwied` (0.05 s), a normal end of the helper (0.02 s), and at the start of a helper after `kill -9` of the last one (0.02 s). A program that set 3,000 rpm during a hold kept them.

The first run there found a fault that fans of the test could not show: the controller reports a new speed only after 20 to 200 ms, so a check right after the write took it for a refusal. The helper now waits up to a second.

**Open:** the installation and the start by launchd, a restart, a sleep, and the gain through the service.

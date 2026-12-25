# Record where a cycle of Qwen4 spends its time

[Issue #128](https://github.com/ddonofrio/lwie/issues/128) asked for a profile of LWIE's own cycle beside Splash's. [The guide](../../modules/apple-m5-pro/qwen4/cycle-profile.md) explains it.

## Decisions

- **The loop records itself and the stages come from a replay.** A cut or a clock inside the measured cycle would change its time, which chooses the rows of the next one.
- **The wait for an expert is a difference.** It happens inside a kernel, so no time of a command shows it. The same pass with its experts in memory does.
- **Sizes share their texts.** The first rows of a tree are a tree too, so one recorded pass serves every smaller size.
- **The host's spans fill the cycle.** Each mark ends the span before it, so no time is without a name.
- **The arithmetic is in the reader**, where tests with made cycles reach it.

## Validation and open work

The tests of the record and of the reader run on every machine, and the code type-checks for Apple silicon. An emulation of Metal on Linux ran the record and the replay on a small made model. No device has run them.

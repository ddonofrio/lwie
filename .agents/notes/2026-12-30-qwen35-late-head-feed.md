# Feed the prediction head of Qwen3.5 during the reply, off until measured

## Problem

The prediction head drafts better on prose and conversation when it has seen the prompt. Feeding it on the way delays the first token by 0.35 to 0.5 s at 7,400 to 10,000 tokens and slows code, where nearly every draft is accepted anyway ([issue #294](https://github.com/ddonofrio/lwie/issues/294)).

## Change

- `PrefillHead::Late` and `NativeModel::set_late_feed` let a prompt keep the residual that enters the last layer ([native_late.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_late.rs)).
- `stream_mtp` feeds the head from it between passes, one block of the prompt at a time, once fewer than 70% of 32 carried drafts are accepted and enough tokens are still to come (`LateTrigger` in [mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp.rs)).
- The attention and feed-forward steps of a prompt block are now functions of their own, which the late feed shares. The dispatches of a prompt stay the same.
- `request_times_by_prompt_mode_and_vocabulary` joins this branch from the measurements of issue #294, with an arm for this form.

It is off. The module does not switch it on, and no request changes.

## Validation

The trigger has unit tests on Linux. The dispatches of the prompt and of the late feed have a host test, which ran on Linux in a copy of the crate. The macOS code passes a type check for Apple Silicon. Nothing has run on a device.

## Open

[MTP-04](../investigations/mtp-04.md) has the design, the constants and the runs that decide.

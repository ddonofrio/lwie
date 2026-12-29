# Describe a number where it is checked

The limits that a client read about a setting and the ones that a check applied were written apart, and two pairs disagreed. `repeat_penalty` with the feature `text-penalties` was described from 0 and accepted above 0. Qwen4's `lookup` was described as 0 to 64 and accepted 0 or 3 to 64. [Issue 275](https://github.com/ddonofrio/lwie/issues/275) found this in point 4.

A [`Domain`](../../module-api/src/lib.rs) of the module API now writes the description and checks the value. The [SDK](../../sdk/src/config.rs) has one table of them for the generation settings, and the [Qwen4](../../modules/apple-m5-pro/qwen4/plugin/src/lib.rs) and [Qwen3.5](../../modules/apple-m5-pro/qwen3.5/plugin/src/lib.rs) modules have one each. A description can say `exclusive_minimum`, `disabled` and `nullable`. A test found a third pair with the last one: null leaves the seed to the module when the profile names none, and no description said so.

The accepted values are the same as before. A refused number now names the setting and repeats its help, so the help of Qwen4's three byte counts and of `max_tokens` gained their limits. The settings with named choices keep their parsers. The meaning of a negative `top_k` or `seed` and the common limit of `top_k` and `penalty_last_n` stay apart, because they are not the range of one value.

A test for each configuration reads the description as a client does and tries both ends, the values beside them, zero and what turns a setting off. With the previous code the SDK test fails at the seed and the Qwen4 test at `lookup`. The code that generates tokens is unchanged, so nothing was timed.

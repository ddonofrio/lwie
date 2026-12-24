# Measure where a Splash decode cycle spends its time

[Issue #44](https://github.com/ddonofrio/lwie/issues/44) asks where Splash spends a decode cycle of Qwen4. The [profile](../../modules/apple-m5-pro/qwen4/splash-profile.md) holds the answers, the tables, the rules fixed before the run and the commands. Expert passes are the largest cost and the largest opening. The dense projections already run near the memory bandwidth. The GPU is without work for 7% to 22% of a launch cycle, because of experts read from the SSD.

Splash reports the time of its host steps, and those steps overlap GPU passes. A trace of every Metal buffer separates waiting from overlap. [splash_profile.py](../../scripts/splash_profile.py) adds it to a separate copy of Splash, in the build that only its tools link, and reads the logs. It holds LWIE's own lines and one-line anchors, and no Splash code enters this repository.

Validation: 57 runs on the M5 Pro finished without a failure. The traced runs stay within the noise of the untraced ones. The reader's tests pass on synthetic logs.

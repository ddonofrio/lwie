# Prepare the profile of a Splash decode cycle

[Issue #44](https://github.com/ddonofrio/lwie/issues/44) asks where Splash spends a decode cycle of Qwen4. The [protocol](../../modules/apple-m5-pro/qwen4/splash-profile.md) fixes the runs, the rules and the commands before the Mac is free. [splash_profile.py](../../scripts/splash_profile.py) reads the logs.

Splash reports the time of its host steps, and those steps overlap GPU passes. A trace of every Metal buffer separates waiting from overlap. The script adds it to a separate copy of Splash, in the build that only its tools link. It holds LWIE's own lines and one-line anchors, and no Splash code enters this repository.

Validation: the reader's tests pass on synthetic logs. The trace applies to Splash 1.9.1 and the inserted Objective-C++ passes a syntax check on Linux against stub declarations. Its build and every measurement are pending on the Mac.

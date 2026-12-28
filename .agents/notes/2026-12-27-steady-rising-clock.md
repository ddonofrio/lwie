# Leave the rising clock after a pause out of the steady verdict

The [steady testbed](../../benchmarks/steady.md) refused 8 of 628 visits in the comparison of Qwen4 with Splash, 7 of them short replies in a GPU at 54 °C or less. Their only slow half second was the first busy one after a pause, while the clock was still rising. [steady.py](../../benchmarks/tools/steady.py) now leaves that sample out for every engine, and the verdict gives its length in `rising_s`.

Validation: two new tests, and the saved samples of the 628 visits judged again. The 8 are accepted and no other verdict changed. A slow GPU is still refused by its later samples, by its temperature or by its fan. Work with single busy half seconds between pauses now shows no clock, and `clock_share` says so. [TESTBED-01](../investigations/testbed-01.md) has the figures.

# Add the scalar reference of the Qwen4 trunk

[Issue #48](https://github.com/ddonofrio/lwie/issues/48) asked for a plain forward pass that device code can be compared with. This change adds the part that needs neither the Mac mini nor Splash's record: [the code](../../modules/apple-m5-pro/qwen4/compute/src/reference/mod.rs), [its sources](../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md) and [its tests](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs). [QWEN4-14](../investigations/qwen4-14.md) holds the question that stays open.

## An outside source for the expected values

The type codes of [the module base](2026-12-24-qwen4-module-base.md) were wrong in the code and in the fixture at once. So the expected values of this change come from llama.cpp. [A generator](../../modules/apple-m5-pro/qwen4/compute/tests/fixtures/reference/generate.cpp) writes a model of four blocks, runs it with llama.cpp at `7b923e60af99239b876f33c192b736623ab573cf` and stores the input and output of each stage. The Rust test makes the same weights from the same seeds. The tiny model has every kind of block. Its 43 tokens include three end tokens, and 32 of them attend to only a part of their blocks.

The test did not compile before the module existed: `unresolved import lwie_qwen4_metal::reference`. The first version that compiled passed every comparison with llama.cpp.

| Comparison | Largest difference, over the root mean square | Limit in the test |
| --- | ---: | ---: |
| Recurrent mixer and attention | 1.7e-6 | 1e-5 |
| Routed and shared experts | 9.4e-7 | 1e-5 |
| Stream mixes and n-gram embedding | 3.1e-7 | 1e-5 |
| Logits of the whole pass | 1.1e-5 | 1e-4 |

The chosen experts and the attended tokens are equal at every position. Other tests cover what llama.cpp does not give: earlier rows keep their bits when tokens follow, the int8 mode, the window of the n-gram hash, the errors and the layout of the records.

## Decisions

- The files are mapped with the system's `mmap`, through two declarations and no new dependency. The other matrices are decoded row by row as they are used.
- [The configuration](../../modules/apple-m5-pro/qwen4/compute/src/reference/mod.rs) checks the metadata that the binder leaves out and that would change a formula: the epsilon of the norms, the sections of the rotation, the list of recurrent blocks, the compress ratios and the optional scales. A file with other values is refused by name.
- The captured rows are the mix that the next block reads, as Splash's draft for this model takes them.

## Validation and open work

On Linux, the example also ran the two sparse files of the synthetic full-size model, which hold zeros. It bound them, went through the 40 blocks and wrote every file with its expected size: 64 tokens took 11 seconds on four cores. This checks the real sizes and the program, and says nothing about the values.

Left for the Mac mini, after issue #43:

- Run the header check of the configuration on the real file. The epsilon, the sections and the optional keys were read in the converter and in Splash, and the real file has not been asked.
- Run the real file in both modes, and report the agreement with Splash, the error of each captured block and the first position that diverges.
- Record the time and the peak memory for a sequence of the length that issue #43 fixes.

The thread that measures Splash read the format of its keys and values from the running server. It is int8 with one scale for each 256 values, so the int8 run is the one that repeats the launch.

# Developing Qwen4 on Apple M5 Pro

Use the [module workflow](../../DEVELOPMENT.md) and [research method](../../research.md). Follow the ticket order in [issue #41](https://github.com/ddonofrio/lwie/issues/41). Run the [compute checks](compute/DEVELOPMENT.md) and the [entry point checks](plugin/DEVELOPMENT.md) on any Mac or Linux machine. They use synthetic files.

Keep this module independent of [Qwen3.5](../qwen3.5/README.md). Each one has its own GGUF reader and refuses the other's file.

The [fidelity protocol](../../../benchmarks/qwen4-fidelity.md) defines when an output agrees with Splash.

The acceptance rule for defaults applies from the first version that runs a model. The [build script](../../../scripts/build) and the launcher build this module, and the project README links [the guide](guide.md). The guide carries the steps that the [installation guide](../../../docs/install.md) leaves to the user. When the comparison of [issue #95](https://github.com/ddonofrio/lwie/issues/95) passes, fill in its open figures, link it from [the documentation index](../../../docs/README.md) and the installation guide, and move its build steps there.

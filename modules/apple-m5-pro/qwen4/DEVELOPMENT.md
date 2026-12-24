# Developing Qwen4 on Apple M5 Pro

Use the [module workflow](../../DEVELOPMENT.md) and [research method](../../research.md). Follow the ticket order in [issue #41](https://github.com/ddonofrio/lwie/issues/41). Run the [compute checks](compute/DEVELOPMENT.md) and the [entry point checks](plugin/DEVELOPMENT.md) on any Mac or Linux machine. They use synthetic files.

Keep this module independent of [Qwen3.5](../qwen3.5/README.md). Each one has its own GGUF reader and refuses the other's file.

The acceptance rule for defaults applies from the first version that runs a model. Until then keep the module out of the [installation guide](../../../docs/install.md), the [build script](../../../scripts/build) and the project README.

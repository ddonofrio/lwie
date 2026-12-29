# Inference modules

Read the [contribution and acceptance guide](DEVELOPMENT.md) before starting a module.

A module implements inference for one hardware target and model architecture. The first target is Qwen3.5 on Apple M5 Pro. A compatible fine-tune can reuse the same execution code through its own [model profile](../docs/architecture/selection.md).

Place each implementation under `modules/<hardware>/<architecture>/`. Add the hardware README to this index and the architecture README to its hardware index. Give contributors a tested device matrix, examples, fixtures and instructions for reproducing the measurements.

- [Apple M5 Pro](apple-m5-pro/README.md) · Metal inference on Apple Silicon

[Declared output](grammar/README.md) is shared by the modules: it holds a reply to a JSON format or to the calls of its functions.

Studies of other engines sit beside the modules. Each one gives its candidate techniques a verdict and a hypothesis record under the [research method](research.md).

- [Splash study](splash/README.md) · Verdicts and implementation plans for the Splash techniques

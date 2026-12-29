# Architecture decisions

These decisions define the contracts that guide implementation. The [project overview](../../README.md) tracks feature availability.

- [Execution modules and model profiles](selection.md) explains the two independent choices made when opening a model.
- [How LWIE runs Qwen3.5 on Apple M5 Pro](qwen35-metal.md) traces weight preparation, prompt processing and generation through the implementation.
- [The Qwen4 module](../../modules/apple-m5-pro/qwen4/README.md) keeps its current status and the map of its design beside its code.
- [Embeddings from the resident model](embeddings.md) defines the embeddings contract across the module interface, SDK and daemon, and the evaluation plan for the Qwen3.5 module.

Add a decision when the rationale spans components. Put the observable behavior and examples in the component guide.

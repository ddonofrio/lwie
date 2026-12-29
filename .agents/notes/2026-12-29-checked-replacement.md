# Check a replacement before the loaded model goes

A load of another model released the resident one before the new module had checked everything. A named Qwen4 draft or Qwen3.5 prediction head that was missing, a memory plan that did not fit and a refused sampling setting each left the engine empty. [Issue 275](https://github.com/ddonofrio/lwie/issues/275) found this in points 1 and 2.

`validate` now calls `Module::prepare`, which takes the path and the generation settings too and completes every check that needs no weight. `load` takes what it left, so the module's directory and tokenizer are read once for a load. For Qwen3.5 [`Planned`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) holds the bindings and the resident bytes of a model whose weights are still in the file, and the head is checked against it.

The SDK used to check changed settings with a `run` request that had no prompt and a `validate` flag that only the code described. The operation `check` replaces it, and `run` always generates. `inspect` sends no `validate`: the model-aware help has to show the settings of a load that would fail, because one of them can be the repair.

The [SDK tests](../../sdk/src/tests.rs) record the operations that reach a module. With such a fixture the previous SDK lost the resident when the load refused its settings and when the sampling settings were refused, and reached `run` without a prompt after a load, `set` and `reset`. The [Qwen4](../../modules/apple-m5-pro/qwen4/plugin/tests/module.rs) and [Qwen3.5](../../modules/apple-m5-pro/qwen3.5/plugin/src/lib.rs) tests send `validate` through the exported entry. The code that generates tokens is unchanged. The check on the M5 Pro is in the pull request.

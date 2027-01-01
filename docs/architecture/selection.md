# Execution modules and model profiles

**Decision.** LWIE resolves two independent questions when a client opens a GGUF or [a folder of safetensors](../../modules/checkpoint/README.md). Which implementation can execute these tensors on this device? Which conversation format and generation settings suit these weights?

## One implementation can serve several models

An **execution module** specializes a model architecture for a hardware target. It owns tensor compatibility, memory placement, cache layout, scheduling inside the model, kernels, and automatic selection of the fastest verified techniques for each supported workload. The module exposes its tuning controls, their ranges and the conditions under which they apply.

A **model profile** is data distributed independently of the executable module. It identifies a particular model, cites its documentation, and provides chat formatting, reasoning mode, sampling defaults and stop behavior. A fine-tune can reuse a compatible implementation with a profile of its own. Profiles can follow a model across hardware targets.

For example, [OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B#recommended-sampling-parameters) and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices) share an architecture. Their recommendations for precise coding agree. For general reasoning, Qwen recommends a different temperature and presence penalty. Each concrete artifact earns its own compatibility and correctness evidence.

## How a load works

1. The SDK discovers installed modules and inspects device capabilities, GGUF metadata and the tensor directory. File names serve as labels only.
2. The module validates architecture, exact tensor names, shapes, layouts, quantization, tokenizer constraints, context capacity and available resources before reading weights. It reports the specific requirement on a mismatch.
3. The SDK requires exactly one installed profile matching both the module architecture and the SHA-256 fingerprint of the GGUF header, or [of the folder](../../modules/checkpoint/README.md#identity). It checks uniqueness before applying any overrides. If the SDK reports `Multiple profiles match this model fingerprint`, keep a single match across the [bundled profiles](../../profiles/README.md) and `LWIE_PROFILE_DIR`, refresh the catalog and retry the load.
4. The SDK combines engine settings, the module's execution defaults and the model profile. Explicit load options take priority for their own fields. Each request can override supported generation settings for that request alone.
5. The module prepares weights and pipelines once. It owns the full inference loop. Each loaded instance keeps its library alive through the last request and resource release.

## What clients can inspect

A client can discover settings by owner, type, default, effective value, valid range, purpose and time of application. Loading, session setup and individual requests are distinct scopes. The export includes engine, module, profile, versions, active choices and override sources. This lets a graphical client present controls and a second client reproduce the same configuration. The host selects the Rust log level for the SDK. The daemon starts at the ordinary information level.

## Acceptance

Validate module selection and profile resolution independently. Test one module with two compatible fixtures and distinct defaults. Test a valid profile against incompatible tensors and a valid layout with an ambiguous identity. Confirm that renamed files preserve both choices and request overrides leave the next request's defaults intact.

For each supported combination, compare a plain load through the public SDK with explicit, documented settings. Require the same output under matched sampling and the same verified performance. Keep deterministic reference workloads separate from model-recommended sampling.

## Replacing a model

### Current SDK

One engine owns one resident model. Generation and replacement both take exclusive access to that engine. The daemon queues a replacement behind the running request. Calling `load` again with the same path reuses the resident model.

For a different path, the SDK validates the incoming file, profile and settings while the current model remains available. The module [checks at this point](../../module-api/README.md) all that is known before a weight is read: the generation settings, a draft or prediction head that a setting names, and the memory that the load needs. A rejected proposal leaves the current model intact. After validation, the SDK releases the old weights, then allocates the new ones. A compatible replacement can reuse the same library. A different architecture can select another installed module.

If the device or the system fails at that point, or a file changed after its validation, the engine is empty. Call `load` again with a suitable file and settings. Use [`eject`](../../sdk/README.md#lifetime) for an explicit release.

### Planned concurrent replacement

A future engine with overlapping requests could retire a model from new work while existing requests retain their original instance. Each instance would keep its module alive through the last callback and completion of device work. This design requires separate tests for in-flight replacement and peak memory.

## Configuration lifetime

The initial configuration comes from the model profile, module and explicit launch arguments. The SDK lets clients set session defaults and override individual generation fields per request. A one-request change expires at completion. Context allocation belongs to model setup. A requested size change reports the required preparation step. Export the values that actually governed a request together with their source.

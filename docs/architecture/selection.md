# Execution modules and model profiles

**Decision.** LWIE resolves two independent questions when a client opens a GGUF. Which implementation can execute these tensors on this device? Which conversation format and generation settings suit these weights?

## One implementation can serve several models

An **execution module** specializes a model architecture for a hardware target. It owns tensor compatibility, memory placement, cache layout, scheduling inside the model, kernels, and automatic selection of the fastest verified techniques for each supported workload. The module exposes its tuning controls, their ranges and the conditions under which they apply.

A **model profile** is data distributed independently of the executable module. It identifies a particular model, cites its documentation, and provides chat formatting, reasoning mode, sampling defaults and stop behavior. A fine-tune can reuse a compatible implementation with a profile of its own. Profiles can follow a model across hardware targets.

For example, [OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B#recommended-sampling-parameters) and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices) share an architecture. Their recommendations for precise coding agree. For general reasoning, Qwen recommends a different temperature and presence penalty. Each concrete artifact earns its own compatibility and correctness evidence.

## How a load works

1. The SDK discovers installed modules and inspects device capabilities, GGUF metadata and the tensor directory. File names serve as labels only.
2. The module validates architecture, exact tensor names, shapes, layouts, quantization, tokenizer constraints, context capacity and available resources before reading weights. It reports the specific requirement on a mismatch.
3. The SDK requires exactly one installed profile matching both the module architecture and the SHA-256 fingerprint of the GGUF header. It checks uniqueness before applying any overrides. If the SDK reports `Multiple profiles match this GGUF header`, keep a single match across the [bundled profiles](../../profiles/README.md) and `LWIE_PROFILE_DIR`, refresh the catalog and retry the load.
4. The SDK combines engine settings, the module's execution defaults and the model profile. Explicit load options take priority for their own fields. Each request can override supported generation settings for that request alone.
5. The module prepares weights and pipelines once. It owns the full inference loop. Each loaded instance keeps its library alive through the last request and resource release.

## What clients can inspect

A client can discover settings by owner, type, default, effective value, valid range, purpose and time of application. Loading, session setup and individual requests are distinct scopes. The export includes engine, module, profile, versions, active choices and override sources. This lets a graphical client present controls and a second client reproduce the same configuration. The host selects the Rust log level for the SDK. The daemon starts at the ordinary information level.

## Acceptance

Validate module selection and profile resolution independently. Test one module with two compatible fixtures and distinct defaults. Test a valid profile against incompatible tensors and a valid layout with an ambiguous identity. Confirm that renamed files preserve both choices and request overrides leave the next request's defaults intact.

For each supported combination, compare a plain load through the public SDK with explicit, documented settings. Require the same output under matched sampling and the same verified performance. Keep deterministic reference workloads separate from model-recommended sampling.

## Replacing a model

Clients manage loaded models. The SDK manages the shared libraries behind them. A replacement first resolves the new file, checks compatibility and chooses the profile. A compatible replacement can reuse the same module while starting with fresh weights, session state and model settings. An architecture change selects another installed module.

Each request retains its model and each model retains the module that created it. Closing a model retires it from new requests. The last active request releases its state and weights after device work completes. The SDK releases a module's library handle only after the last dependent instance and callback have finished. The operating system controls code residency.

Test replacement across two profiles on one module, across two modules, during a live request and with a rejected incoming file. Preserve the active model through compatibility checks. Expose a distinct close operation for clients that want to release the old weights before allocating the next set.

## Configuration lifetime

The initial configuration comes from the model profile, module and explicit launch arguments. The SDK lets clients set session defaults and override individual generation fields per request. A one-request change expires at completion. Context allocation belongs to model setup. A requested size change reports the required preparation step. Export the values that actually governed a request together with their source.

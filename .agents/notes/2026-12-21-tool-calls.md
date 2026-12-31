# Serve tool calls through chat completions and Responses

The maintainer asked for tool support so that applications can use LWIE as their inference engine. Both HTTP routes rejected `tools`, and the Qwen3.5 module rendered only a leading system message followed by alternating user and assistant text.

The [module renderer](../../modules/apple-m5-pro/qwen3.5/plugin/src/template.rs) now follows the complete chat template stored in OmniCoder's GGUF, read from the local Hugging Face cache. It renders tool declarations, assistant reasoning after the last query, assistant `tool_calls` and grouped tool results. [The call reader](../../modules/apple-m5-pro/qwen3.5/plugin/src/tools.rs) withholds `<tool_call>` output after the reasoning and returns parsed calls with the result. The [daemon](../../daemon/README.md#tool-calls) validates function tools, converts arguments between JSON strings and objects and returns OpenAI tool calls in full and streamed replies on both routes.

Validation: `./scripts/check` on Linux. The renderer reproduces the eight llama.cpp single-turn references and three multi-turn conversations rendered from the stored template with Jinja 3.0.3. The [service test](../../scripts/service_test.py) exercises both routes through the fixture module.

Open work: `tool_choice` `required` and named functions need constrained generation.

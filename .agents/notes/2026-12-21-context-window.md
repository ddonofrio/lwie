# Publish the loaded context window

The maintainer asked the service to publish the context window configured in the engine. Clients could read it only through the private control socket.

The [model routes](../../daemon/src/http.rs) now add the resident model's `context` setting to each entry as `context_length`, the name OpenRouter uses, and `max_model_len`, the name vLLM uses. The value comes from the loaded configuration, so it includes an explicit launch option. The fields are omitted for a module without a `context` option. The [service guide](../../daemon/README.md#context-window) documents both names.

Validation: `./scripts/check` on Linux. The [service test](../../scripts/service_test.py) loads the fixture with its default and with an explicit capacity and reads both routes. It failed before the change because the fields were absent. The Apple M5 Pro device run is pending.

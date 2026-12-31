# Service fixture

This small native library provides two synthetic model identities for [service integration tests](../service_test.py). It emits a fixed output split through a UTF-8 code point. A request with a `response_format` gets that format back as its text. A request for [token scores](../../daemon/README.md#token-scores) gets made-up ones that are the same each time, and then each byte of its last message counts as a token of the prompt. Tests select the library explicitly by path. Automatic discovery uses the production module filename prefix. See [development](DEVELOPMENT.md).

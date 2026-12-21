# Service fixture

This small native library provides two synthetic model identities for [service integration tests](../service_test.py). It emits a fixed output split through a UTF-8 code point. Tests select the library explicitly by path. Automatic discovery uses the production module filename prefix. See [development](DEVELOPMENT.md).

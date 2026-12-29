# Check the size of an embedding

[Issue 285](https://github.com/ddonofrio/lwie/issues/285), point 3. A module declares its embedding `dimensions`, and nothing compared them with the vectors it returned. A finite vector of another size would have reached the application, and an HTTP client as a success. The present Qwen3.5 module returns the declared size, so this was a missing check and not a failure.

[`Engine::embed`](../../sdk/src/lib.rs) now compares the two before the application's callback. A vector of another size ends the request with an error of the module, and the daemon answers 500 with the code `server_error`. The check is one comparison for each vector. Correct vectors cross as before.

An [SDK test](../../sdk/src/tests.rs) returns a vector that is too small and one that is too large after a correct one, and the [service test](../../scripts/service_test.py) asks the fixture for a small one, alone and second, as `float` and `base64`. Both fail with the previous code: the SDK returned the vector and HTTP answered 200. Generation is unchanged, so nothing was timed.

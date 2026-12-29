# Carry the kind of a failure across the module boundary

[Issue 275](https://github.com/ddonofrio/lwie/issues/275), the second half of point 6. Modules and the SDK returned text, and the daemon guessed from it whose fault an error was. A failure of the device before the first token answered 400, as if the client had sent a bad request.

[The module interface](../../module-api/README.md#failures) now returns a `Fault`: a message and a kind, `Invalid`, `Context` or `Internal`. The code that finds the failure sets the kind, and it crosses in the V1 reply. The SDK returns the same type and sets the kind of its own failures. `Failure::classify` is gone from [the daemon](../../daemon/src/worker.rs), which takes the kind over. An `io::Error` converts to `Internal`. Text has no conversion, so a new error cannot leave out its kind.

## What changes outside

- A failure of the module, the device or the system answers 500 with `server_error`, also before the first token. It was 400 with `invalid_request`.
- The error of the public SDK is `lwie::Fault` and no longer `String`. It implements `Error` and prints the same message.
- The Qwen3.5 module refuses token IDs outside its vocabulary as an invalid request, before the device.
- A module built for the previous version does not read as one of this version when it reports an error. Build the host and its modules together, as `scripts/build` does.

## Checks

Tests of the module interface, the SDK, both plugins and the daemon assert the kinds. [The service test](../../scripts/service_test.py) asks the fixture module for one failure of each kind before the first token, on chat and responses, and expects 400 and 500. Success replies keep their form, and no path of generation changed, so nothing was timed.

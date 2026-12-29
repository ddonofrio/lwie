# Draw a new seed for each request

[Issue 285](https://github.com/ddonofrio/lwie/issues/285), point 2. The SDK guide says that `seed: -1` draws a new seed for each request. With a profile that names a seed, those of Qwen3.5 and OmniCoder, the SDK drew the number while it applied the setting. A `-1` given to `load` or `set` became one fixed seed for every later request. In a request it worked, and that is the way HTTP takes, so an HTTP client saw no failure. Qwen4 has no seed in its profile and was right, but it read the random source of the system in each check too.

## Change

- The setting keeps the choice: a number is a fixed seed, and null is a new one for each request. `-1` becomes null for every profile, and null itself is accepted. `info`, `export` and `resolve` show null, with the scope that chose it.
- [`Engine::run`](../../sdk/src/lib.rs) draws once, after the settings of the request are resolved, and reports the number as `seed` in its result, as the Qwen4 module already did. A drawn seed has 53 bits, so that a client that keeps numbers as doubles returns it unchanged.
- A profile without a seed still leaves the draw to the module.
- A module that needs a number gets the seed of the profile when settings are only checked. The Qwen4 module checks without reading the random source.
- `seeded` is false for a drawn seed. It was true for a `-1` in a request. Only the Qwen4 module reads it, and its profile never took that path.

## Evidence

The [SDK tests](../../sdk/src/tests.rs) replace the random source with a counter. They state the seed of each generation for a choice made in the load, the session and the request, and that `load`, `set`, `reset`, `resolve`, `info` and refused changes draw nothing. With the previous code two generations after a load with `-1` got the same seed. Fixed seeds and the seeds of the profiles reach the module as before.

The draw happens once before a generation, only where someone asked for a new seed, so nothing was timed.

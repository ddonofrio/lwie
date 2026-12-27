# Accept what a client of Splash sends

**Date.** 2026-12-25 · **Issues.** [#156](https://github.com/ddonofrio/lwie/issues/156), [#147](https://github.com/ddonofrio/lwie/issues/147)

A client that works with Splash failed with LWIE on small things: a null field, an empty `logit_bias`, `seed: -1`, no `model`, `top_k: 0`. The issue lists every difference found by reading both servers. This change takes the first group.

- **Reasoning in a field of its own.** The server asks the module for a mark (`mark_reasoning`), and splits the text at `</think>`. Only a module that knows the mark changes, so replies of Qwen3.5 stay as they were. A stop string can still match inside the reasoning, as in Splash.
- **Streams answer within two seconds.** The server used to wait for the first token before it sent the headers. An error in that time is still an HTTP error. A later one is an event, followed by `[DONE]`.
- **Broken calls of the history** now reach the module. Qwen4 renders them as Splash does, and Qwen3.5 refuses them with the message that the server gave before.
- **top_k without a limit** needs the feature `any-top-k` in the manifest of the module. The SDK keeps 1 to 128 for the others.
- **Penalties for Qwen4** by the rule of Splash, on the device and over the whole text. A row of a pass counts its own path and not its siblings. A request without penalties encodes the same commands as before.

**Checks.** Tests of the server over HTTP with the fixture module, of the split at every cut of the text, and of the odds against a full sort. On the Mac mini, on 2026-12-27, the device tests `head_parts`, `output` and `verify` pass, and the service answers 24 requests of such a client as it should, with penalties, with `top_k` 0, -1 and 1000, and with repeated seeds.

**Left.** The times on the M5 Pro of a request with penalties or without a limit, which reads the whole head and skips no token. Output held to a grammar, `/v1/messages`, stored responses.

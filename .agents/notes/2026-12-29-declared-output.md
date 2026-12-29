# Hold a reply to its declared format

Issue [#157](https://github.com/ddonofrio/lwie/issues/157).

## Problem

A request for JSON, or for a forced call, got HTTP 400. Clients that need output they can parse had to ask again until it was right.

## Change

- The new crate [`modules/grammar`](../../modules/grammar/README.md) reads what a request declares and says which tokens can follow any beginning of the reply. It uses llguidance (MIT) for the grammar.
- Both modules draw from those tokens alone. Speculation stays: each checked row asks with its own path. Nothing changes in a shader, and a request that declares nothing takes the path of before.
- The chat, Responses and Messages routes accept JSON formats, forced calls and `strict` functions. The feature `declared-output` tells the SDK that a module holds them.

## Decisions

- The reasoning is free, and the answer after it is held. Holding the reasoning too would change how the model thinks.
- The exact scores of the whole vocabulary are read only where the best tokens do not settle the draw.
- `strict` decides what an unsupported keyword of a schema means: an error, or no rule for that keyword.
- Refused guesses are not taken out of the draft's tree. That costs rows at most and changes no reply.

## Validation

Tests write random admitted replies and read them back, and compare each draw with a full sort of the admitted tokens. The service tests and the OpenAI and Anthropic clients pass against the fixture. On an x86 Linux machine with the vocabulary of 248,320 tokens, making the vocabulary took about 0.5 s and 65 MB, compiling a schema 1.5 to 3 ms, and one question 0.01 ms on average in JSON and 0.66 ms in the raw string of a call.

**Open:** real replies of both models on the Mac, and the time of a cycle with a rule and without one.

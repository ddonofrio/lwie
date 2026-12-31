# Carry token scores from a module to the chat reply

## Problem

An experiment needs to know how sure the model was of each token that it wrote or read. The chat route refused `logprobs`, and no module returned such values.

## Change

- `/v1/chat/completions` takes `logprobs`, `top_logprobs` and `lwie_prompt_logprobs`, and passes them to the module at the top level of the request. The [service guide](../../daemon/README.md#token-scores) has the fields and their units.
- The records travel in the final result of the module, as the [module interface](../../module-api/README.md) describes, so the token callback, the queue and its events stay as they were. A stream sends them in one chunk before the finish.
- The feature `token-scores` says that a module returns them. The SDK refuses the request without it, and the daemon refuses it before it waits in the queue, so that a stream gets the status 400 too.
- [`logprobs.rs`](../../modules/apple-m5-pro/qwen3.5/plugin/src/logprobs.rs) in the Qwen3.5 plugin turns a row of raw scores into the records and tags each token with its phase. It has no device code.

## Decisions

- A row with a score that is not finite is an error. The pruned selection writes minus infinity where it did not score a token, so such a row is no distribution of the vocabulary.
- `top_logprobs` without `logprobs: true` changes nothing in a request that asks for no scores, as before. Together with `lwie_prompt_logprobs` alone it is an error.
- A mark such as `<tool_call>` that comes in several tokens counts from the one that completes it. The tokens before it keep the phase that they had when they came.

## Validation

The statistics match a second calculation from the definitions on 200 random rows, with ties, and on rows of 248,320 scores, where the probabilities sum to one within 1e-9. The phases match the parser of tool calls for every width of the pieces. A test holds the engine request, the reply and the stream of a request without the fields to the text that the daemon gave before the change. The service tests read synthetic records of the [fixture](../../scripts/fixture/README.md) through HTTP. All of it ran on x86 Linux.

**Open:** the Qwen3.5 module does not list the feature yet, because nothing on the device reads the rows. No model serves these values.

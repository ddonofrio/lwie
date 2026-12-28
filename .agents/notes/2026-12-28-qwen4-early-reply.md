# Keep the copy of a long Qwen4 conversation when a reply comes back changed

A client sends the replies of a conversation back as text. If an early reply split into other tokens and the end of the last one differed too, LWIE read the whole conversation again. Now the prompt takes the tokens that the engine holds up to the last place that both share, and starts from the copy there. The same happened when a client changed its last message after such a reply. There the first token now comes after 0.12 s in place of 11.35 at 33,200 tokens. One of 28 long follow-up turns beside Splash had taken 44.67 s, against 8.3 in the others.

- `take_tokens` in [the plan of a prompt](../../modules/apple-m5-pro/qwen4/compute/src/prefix.rs) no longer gives up at the first difference.
- [Long conversations beside Splash](../../benchmarks/results/qwen4-long-conversation/README.md) has that turn and the rates at 100,000 and 129,000 tokens.

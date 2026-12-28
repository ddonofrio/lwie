# Read a Qwen3.5 prompt at the unused end of the K/V caches

A prompt's work space takes the slots after its end in the K/V caches, which are wired for the whole context anyway. [MEM-02](../investigations/mem-02.md) records the cause, the form and the measurement: about 1 GiB less while a prompt of 10,000 or 50,000 tokens is read, below llama.cpp, at the same speed.

- `Places` maps the pieces of the work space, and `MetalEncoder` resolves a slice when it binds it. The block layouts are unchanged.
- What does not fit goes into a buffer. A context with no room allocates what it did before.
- A session of several sequences keeps its prepared buffers.

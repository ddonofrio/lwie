# A Qwen4 prompt works inside the expert store

Each prompt took fresh buffers from macOS while the expert store gave chunks back, and a thread took the chunks again beside the next step. Now the first 20 chunks of the store are one buffer. The store empties as many as the prompt needs, lends the bytes, and takes them back. `Options::inside` is on by default. [QWEN4-100](../investigations/qwen4-100.md) has the times: the first two tokens together come 5 ms sooner at 256 tokens, 12 at 1,000, 27 at 4,000 and 41 at 32,000.

- Lent memory has the bytes of experts, and never zeros. A kernel of the prompt pass cannot count on zeros.
- `Prompt::window` lies in that memory. A caller that keeps it past the next pass tells `Engine::lend`, as the draft does.
- The store never gets smaller than its first 20 chunks, 1,091 MB. `the_work_takes_the_bytes_that_the_store_gives` fails if the longest prompt needs another number.
- Experts of the last tokens in the store, `Options::prime`, do not shorten the step after the prompt and stay off ([QWEN4-99](../investigations/qwen4-99.md)).

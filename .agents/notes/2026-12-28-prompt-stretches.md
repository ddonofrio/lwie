# Read a long Qwen3.5 prompt in stretches

A prompt above about 82,000 tokens runs as several commands. Each has its work space in the free end of the K/V caches after its own last position. [MEM-03](../investigations/mem-03.md) records the cause, the form and the measurement: at 110,000 tokens the prompt holds 12.58 GiB instead of 13.7, below llama.cpp, and takes 2% less time.

- `prompt_space::stretches` plans them and `NativeModel::advance_in_stretches` runs them. `Plan::set_stretch` selects the blocks of one.
- `weight_parts` splits an expanded tensor by rows. A tensor that is whole has one part, so shorter prompts dispatch what they did.
- `LWIE_TEST_SEPARATE_PREFILL` runs a prompt whole, for the device check.
- A stretch starts on a multiple of its block width. `HybridEncoder` refuses a packed tensor larger than the room that a stretch keeps for the rank projections.
- The full blocks of a later stretch run the kernels of a block of 2,048 (`HybridEncoder::is_direct`).

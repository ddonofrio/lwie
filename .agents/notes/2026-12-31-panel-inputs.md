# Pass the feed-forward activation in the order that its product reads

The down product of a prompt block read its FP16 input by position, while each tile of its kernel takes 64 positions of every column. The up product now writes that input in panels, with the 64 positions of a column side by side. It swaps its two operands to do so, so no pass packs the panels, and the memory stays the same ([PREFILL-08](../investigations/prefill-08.md)).

`panel_inputs` covers full blocks of 2,048 positions and keeps every bit. On the M5 Pro it takes 59.5 ms of GPU time off a prompt of 10,000 tokens, 118.6 off one of 20,000, 171.8 off one of 30,000 and 309.6 off one of 50,000. The same layout in the narrower last block showed no gain and was left out.

The panel kernels hold their operands in another order, so an update of the system's library could give them other bits. When a session of one sequence enables them, it runs each one over a small made plane and compares the bytes with those of the usual kernels ([check](../../modules/apple-m5-pro/qwen3.5/compute/src/panel_inputs.rs)). Any difference leaves the form off. The check adds about 23 ms to a load, and about 85 more to the first one of a new build.

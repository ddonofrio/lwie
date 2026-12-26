# Keep the Qwen4 head in two parts and skip tokens by a bound

[Issue #97](https://github.com/ddonofrio/lwie/issues/97) timed a head that estimates every score from the four high bits of the codes and reads the two low bits only for tokens that can be among the best. It was faster up to 8 rows, but it stood beside a second copy of the head, whose memory is worth more as expert slots.

[The head](../../modules/apple-m5-pro/qwen4/head.md#skipping-tokens) now has one copy: the high bits in the order of the dense products, and the low bits behind them by token. The engine, the draft and the products with all scores read these parts.

## Decisions

- Passes of more than 8 rows score the whole head. The trial lost 0.02 to 0.05 ms at 16.
- `Engine::scores` panics unless `Form::scored` asks for every score, because a skipped token has an estimate. The programs that compare scores ask for them. They get the formula of the selection, so both agree bit for bit.
- An engine with the head in registers uses that formula at every size of a pass, so the rows beside a row still change no bit of it.
- The draft reads the low bits too. Leaving them out reads 30% less, but changes some guesses, so it stays on. It would take 0.1 ms off a run, and nobody has counted the tokens that it loses.
- The rows can be in BF16, as the engine stores them from three rows on. The norm of a row and the exact scores read the same rounded values as the estimate.

## Validation and open work

The times below came before the [rule for steady measurements](../../benchmarks/steady.md) and are provisional. Each arm had two processes, and nothing held the clock. The whole passes are timed again with four processes an arm before this merges, and the draft's run after that.

- On the Mac mini whole passes of 1 to 8 rows are 0.24 to 0.41 ms shorter, passes of 9 to 16 rows 0.04 to 0.22 ms longer, and the draft's run 0.02 to 0.04 ms longer. [The table](../../modules/apple-m5-pro/qwen4/head.md#skipping-tokens) has the times.
- The device tests of the head, the engine, the draft, the prompt, the reuse of a prompt, the verify pass and the loop pass there at f451b2c4. `engine` needed its count of dispatches changed first, because the head has four more.
- The fidelity gate passes: 95.95% of first choices at 1 row and 95.51% at 8, with a mark of 94.51%.
- The first run ended with 150 MB more in the footprint, which the allocator kept after the split. The memory for the split is a Metal buffer since then, and the footprint is back at 18.68 GB.
- No other kernel removed the loss at 16 rows.
- With 128 tokens a row, skipping lost from 2 rows on. So a pass whose rows select more than 240 tokens in all scores the whole head. That limit is interpolated. All 363 device tests pass with it on the Mac mini, in the joined engine at 283ae761.

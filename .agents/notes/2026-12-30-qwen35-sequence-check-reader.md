# Set one attention reader in the joint-pass checks of Qwen3.5

## Problem

Two device checks ask that a joint pass leaves the bits of plain steps, and both failed on `main` and in pull request 306 ([issue #329](https://github.com/ddonofrio/lwie/issues/329)). Their `load` set no attention reader. The default takes a plain step with the split reader and, from 2,048 positions, several rows of one sequence with the matrix reader. So the checks compared two readers.

## Change

- `load` in [sequences_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences_check.rs) sets the split reader for steps and passes.
- Two other checks run wide passes in long contexts and go back to the default reader: `sequences_speculative_joint_returns_each_sequence_alone_ids_on_the_dumps`, which compares replies, and `sequences_speculation_measure`, which times them ([sequences_speculate_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/sequences_speculate_check.rs)).
- The remaining checks that use `load` run one row for each sequence, stay below 2,048 positions or choose their own reader.

The engine is unchanged.

## Validation

On the M5 Pro both checks had 0 failures at `1f47895f` with one reader for steps and passes ([results](https://github.com/ddonofrio/lwie/pull/306#issuecomment-8205460702)). With this change both pass on the M5 Pro at `f557714d`, the 3,000-token sequence included, and so do the other joint checks ([results](https://github.com/ddonofrio/lwie/issues/329#issuecomment-8212418667)).

## Open

Both checks, and the others that use `load`, on the M5 Pro at the commit of the pull request.

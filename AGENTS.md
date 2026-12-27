# Working on LWIE

**1. Performance by default.** A module qualifies only when loading it with its defaults reproduces the fastest verified configuration for the target hardware with the settings supplied by the independent [model profile](docs/architecture/selection.md). Prove this through the public SDK. This rule applies to every module.

2. Start at the [README](README.md) and [development guide](DEVELOPMENT.md). Read the relevant subsystem's README and development guide. For inference changes, follow the [module acceptance criteria](modules/DEVELOPMENT.md).
3. State the scope, acceptance tests and risks. Write the focused failing test first. Preserve reference inputs, numerical behavior and measured conditions. Obtain maintainer approval before changing any of them.
4. Work on one reviewable change. The most capable model designs and approves, the general-purpose model implements, and every pull request gets a peer review. Follow [design, implementation and review](DEVELOPMENT.md#design-implementation-and-review). Keep local work, commits, pushes, merges and releases within the maintainer's explicit scope. Only the maintainer changes the [version stage](DEVELOPMENT.md#version-stages).
5. Write English documentation in affirmative language. State each mandatory condition precisely. Update the linked guides, parent index and [development log](.agents/notes/README.md) in the same commit. Read the [investigation journal](.agents/investigations/README.md) before starting an investigation, and record the investigation and each status change there.
6. Report commands, outcomes, skipped checks and reasons. A hardware claim requires evidence on the named device. Take every time and rate on a Mac with the [steady testbed](benchmarks/steady.md): a run without its accepted verdict supports no claim.
7. Credit the designer as author and contributing implementers as co-authors. Follow the [attribution rules](DEVELOPMENT.md#commit-attribution). Preserve licenses and notices.

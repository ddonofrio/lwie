# Define the version stages

The [development guide](../../DEVELOPMENT.md#version-stages) named the `-alpha` suffix without saying what it promised. The maintainer defined four stages: alpha, beta, release candidate and stable. The guide now states the meaning of each one and that only the maintainer changes the stage. The [agent rules](../../AGENTS.md) repeat that limit, because agents raise the version in every change.

The suffixes use a hyphen, as in `-beta`, because Semantic Versioning and Cargo require it before a prerelease name. The project stays in alpha.

The version went from 0.6.2-alpha to 0.6.4-alpha, because [pull request 56](https://github.com/ddonofrio/lwie/pull/56) already used 0.6.3-alpha.

## Validation and open work

The documentation checks passed. The change touches documentation and version metadata only, so inference stays the same. No work is open.

The review corrected the alpha row. The features in development are the part that is not ready to use, not the whole version.

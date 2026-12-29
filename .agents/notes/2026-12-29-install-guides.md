# Install the beta from a beta commit

The [installation guide](../../docs/install.md) named 0.58.36-beta and checked out a commit that reports itself as 0.58.34-alpha. It lacked the check of the size of an embedding too. The guide now pins `5c0292e3`, which is 0.58.36-beta. Its folders are called `lwie-beta`, so that a change of version leaves the commands alone.

The download of the model in that guide started from zero after an interruption. It now continues, as the one of the [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) does. The Qwen4 guide told the reader to build from a checkout and named neither the way to get one nor the commit. It now gives both, and clears the variables that change where the build goes and which libraries load.

## Validation and open work

On Linux, a fresh clone at the pinned commit built with the launcher, and the Qwen4 module built by name. The run of both guides on the Mac, with the downloads, is open. At a release, the guides pin its tag. The tag and the release wait for the maintainer's approval.

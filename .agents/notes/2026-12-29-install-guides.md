# Install the beta from a beta commit

The [installation guide](../../docs/install.md) named 0.58.36-beta and checked out a commit that reports itself as 0.58.34-alpha. It lacked the check of the size of an embedding too. The guide now pins `5c0292e3`, which is 0.58.36-beta. Its folders are called `lwie-beta`, so that a change of version leaves the commands alone.

The download of the model in that guide started from zero after an interruption. It now continues, as the one of the [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) does. The Qwen4 guide told the reader to build from a checkout and named neither the way to get one nor the commit. It now gives both, and clears the variables that change where the build goes and which libraries load.

## Validation and open work

On Linux, a fresh clone at the pinned commit built with the launcher, and the Qwen4 module built by name. Every download of both guides ran in full on Linux, and each sum matched.

Both guides then ran from start to finish on the Mac mini at that commit, with links to model files that were already there. No command failed. `brew install` in section 8 stopped at a question of Homebrew 7, so the guide now sets `HOMEBREW_NO_ASK=1`. That line itself has not run on the Mac. Both guides now name port 8081, which the service opens for embeddings.

At a release, the guides pin its tag. The tag and the release wait for the maintainer's approval.

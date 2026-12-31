# Pin the tag of the beta in both install guides

[Development log](README.md) · [Issue #334](https://github.com/ddonofrio/lwie/issues/334)

Both [installation guides](../../docs/install.md) checked out `acb3164f`, 0.59.3-beta. The maintainer chose `v0.59.25-beta` as the tag of the beta, so the guides now check it out. Step 3 of [the Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) builds with `scripts/build`, which has built the Qwen4 module since 0.59.4-beta.

**The version stays 0.59.25-beta in this change**, so that the tag and the version of its commit agree. It is the last commit before the tag.

Both guides ran from the first to the last command on the Mac mini at `83c6fef5`, with this text and that commit in the place of the tag. No command failed, and each guide has the record. The commits from there to the tag change reports, guides and version numbers.

Open: the run at the tag itself, which is recorded in the issue.

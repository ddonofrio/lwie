# Say which Qwen4 files LWIE accepts

## Problem

The [Qwen4 guide](../../modules/apple-m5-pro/qwen4/guide.md) said that LWIE refuses a changed model file. LWIE compares only the header, and the first file that the publisher replaced on 2026-12-07 has the header of the tested one. A reader who skipped the check of the sums would load untested weights without a warning. The [documentation index](../../docs/README.md) had no link to the guide.

## Change

The guide says that a file with the same header is accepted, that the newer file is one, and that the sums of step 2 tell them apart. The index links the guide. The behavior of LWIE stays the same.

## Validation

The first 11,006,560 bytes of both revisions were read from the publisher on 2026-12-31. Both have the SHA-256 `bf29c0ed4c61b48f292a4892e6a788cdc146279f247cbddab51aadf2714910eb`, the fingerprint in the [profile](../../profiles/qwen4-35b-a3b.json). `scripts/check_docs.py` passed.

## Open

The weights of the newer file are untested. At the tag, both installation guides have to pin it and run on the Mac ([issue #334](https://github.com/ddonofrio/lwie/issues/334)).

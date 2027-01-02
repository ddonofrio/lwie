# State decisions without recounting who asked

[Development log](README.md) · [Standing orders](../../AGENTS.md)

## Problem

Notes, journal entries and guides recounted what had been asked, approved or ordered in conversation. A reader needs the decision and its technical reason.

## Change

- The notes, the [investigation journal](../investigations/README.md), the benchmark pages and the guides state each decision by itself. The technical decisions, dates of measurement and figures are the same.
- [AGENTS.md](../../AGENTS.md) has the rule, for files, commit messages, issues, pull requests and comments.

The version moves to `0.60.2-beta`.

## Validation

`python3 -B scripts/check_docs.py` passed. Only text and version metadata changed, and nothing was measured.

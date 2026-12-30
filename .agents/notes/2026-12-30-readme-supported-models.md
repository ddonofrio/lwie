# List the supported models in the README

## Problem

The [README](../../README.md) named the supported models inside a paragraph, as the first and the second target. Each new model needed new prose.

## Change

The paragraph says how LWIE pairs a model family with a chip, and a list below it names the supported pairs. A new model adds one line to the list. The maintainer approved the wording.

## Validation

`scripts/check_docs.py` passed. No other page repeats the old paragraph.

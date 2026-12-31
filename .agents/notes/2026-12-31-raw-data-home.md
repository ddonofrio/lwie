# Give the raw measurements a permanent branch

[Development log](README.md) · [Where the raw runs are](../../benchmarks/results/README.md#which-speeds-are-final)

The raw files of the measurements before the beta were on a working branch with an automatic name. Four pages of `main` and many issues linked to it.

**They are now on the permanent branch [`benchmark-raw-data`](https://github.com/ddonofrio/lwie/tree/benchmark-raw-data)**, with their whole history. It has about 43 MB in about 1,360 files that `main` lacks, nearly all of them raw lines and samples. In `main` they would enlarge every clone for data that few readers open. The data behind the published figures was in `main` already.

`main` gains the [logs of both installation guides](../../benchmarks/results/beta-series/README.md), at the tag of the beta and just before it. The links in the journal, the notes and the issues name the new branch. `python3 -B scripts/check_docs.py` passes. No code changes, and nothing was measured.

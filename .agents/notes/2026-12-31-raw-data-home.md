# Give the raw measurements a permanent branch

[Development log](README.md)

The raw files of the measurements before the beta moved from a working branch with an automatic name to one with a permanent name. The links in the journal, the notes and the issues followed. `main` gained the [logs of both installation guides](../../benchmarks/results/beta-series/README.md), at the tag of the beta and just before it.

The maintainer withdrew this decision on 1 January 2027: [the repository holds no raw data](2027-01-01-no-raw-data.md), and that branch is deleted. `python3 -B scripts/check_docs.py` passed. No code changed, and nothing was measured.

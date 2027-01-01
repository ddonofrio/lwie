# Keep raw measurements out of the repository

[Development log](README.md) · [Benchmark results](../../benchmarks/results/README.md)

## Problem

The repository held 45 MB of raw records of the benchmark studies, and a second branch held 42 MB more. Every clone paid for files that the published tools and method can produce again. The maintainer decided that the repository holds no raw benchmark data.

## Change

- The compressed traces, ledgers and process records of every study are out of `main`, with their indexes. The reports, tables, charts, manifests, programs and methods stay, and the checksums cover the files that stay.
- The [prompts and stock replies](../../benchmarks/results/omnicoder-m5-pro-v2/inputs/README.md) of the first study were inside its archives. They are inputs of every later OmniCoder study, so they now stand as files, and the runners read them there.
- The [rules and programs of the forms before the beta](../../benchmarks/results/beta-forms/README.md) stood only beside raw files on the other branch. Open issues name their steps, so they are in `main`, with the tests of four steps as a patch.
- The guides package a run in its work folder and copy only its results to the repository. The report tool of the Qwen4 comparison leaves the process records where they are.
- [AGENTS.md](../../AGENTS.md) has the rule.

The tests of the third and fourth study that rebuild a synthetic run from the raw records of the first are skipped without those records.

## Validation

`python3 -B scripts/check_docs.py` and the tests of the benchmark tools and protocols passed on Linux. Every digest of the remaining checksum files matches its file, and the prompts match the digests in the manifests. No engine code changed, and nothing was measured.

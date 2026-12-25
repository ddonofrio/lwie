# Withdraw the speed reports of Qwen3.5

The maintainer asked on 25 December 2026 to delete the speed reports and to take the charts out of the README. The GPU of the Mac mini runs at a different clock depending on what ran before, so the same binary gives different speeds. [Measured values](../../benchmarks/results/README.md#speed-is-being-measured-again)

Removed: the written reports of the v0.0.1 and 0.5.0-alpha studies, of the paired generation and of the SDK check, one figure index and 193 charts. The README keeps one paragraph in place of its performance section.

Kept: raw evidence, ledgers, summaries, CSV tables, methods and programs, which the audit and the repeated measurement need. The README of each study now holds its output checks and memory. Pages that quote a speed carry a notice, and the recorded decisions stay as they were.

The release tools now leave charts and Markdown out of the checksum lists. Those lists lost the lines of the removed files and nothing else changed in them. The replay of the 0.5.0-alpha data gives every JSON and CSV byte for byte. The replay of the two v0.0.1 packages stops on `summary.json`, before and after this change: the only differing field there is the recorded list of digests of the benchmark tools, which later commits changed. Every number is equal.

Open: the repeated Qwen3.5 measurement, with the same rest and order for every program.

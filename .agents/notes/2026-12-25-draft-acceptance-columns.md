# Read the draft counts of the 0.5.0-alpha report by name

The MTP acceptance table of the [0.5.0-alpha study](../../benchmarks/results/omnicoder-m5-pro-v3/README.md) showed the proposed count under Accepted and the accepted count under Proposed. Verifications and Bonuses were exchanged too. The generator wrote the values in the key order of `summary.json`, which is alphabetical, under headers in another order. It now reads each count by its name and stops when proposed differs from accepted plus rejected. Issue [#117](https://github.com/ddonofrio/lwie/issues/117) reported the error.

The report itself was [withdrawn](2026-12-25-withdraw-speed-reports.md) before this change was merged, so the correction remains in the generator. The percentages, the summary, the CSV files, the figures and the README charts were correct.

Validation: the new test of the column order fails to import on the earlier script and passes on this one, with all 24 study tests. The offline replay reproduced every JSON and CSV file byte for byte. A separate script recomputed the 736 plotted generation, prefill and requests-per-hour values from the raw ledgers and matched each engine, case and visit. The plotted memory, speedup and acceptance values rest on the replay alone.

# Separate the artifact encoding from the offline verifier

[Issue 275](https://github.com/ddonofrio/lwie/issues/275), point 8. `benchmarks/tools/validate.py` held both the canonical form of an artifact and the rules of a result, so every tool that wrote a file imported the verifier.

[`artifacts.py`](../../benchmarks/tools/artifacts.py) now holds the form: canonical JSON, compressed lines, digests and paths inside a run. The functions moved without a change. The runner, the ledger, the packer, the aggregation, the plots and the fixture import them from there, and the verifier too. `validate.py` still offers the names, because studies published under `results` import them from it and stay as they were run.

The offline fixture, written with the old and the new code, is equal in every file but the summary and the index. These record the digests of the tools' sources, which changed, and are equal without them. A summary made from now on therefore names other source digests. No measurement changed.

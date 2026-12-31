# Fix the tolerance and compare embeddings one engine at a time

The maintainer approved the tolerance for comparing LWIE's embeddings with llama.cpp: a cosine similarity of at least 0.999, with the maximum absolute difference reported. The [module criteria](../../modules/DEVELOPMENT.md) require that agreement before the test, and no test had run. The [embeddings decision](../../docs/architecture/embeddings.md#decisions) and [EMBED-01](../investigations/embed-01.md) record it.

The review of [pull request 31](https://github.com/ddonofrio/lwie/pull/31) pointed out that the [comparison](../../benchmarks/embeddings.py) could mistake a different input for a numerical difference. It now stops when a service counts a different number of tokens than the supplied IDs.

The comparison can also read LWIE's vectors from the SDK example's output. Two copies of the model leave little of a 24 GiB Mac, so the engines run one after the other.

Validation on Linux: the [comparison tests](../../benchmarks/tests/test_embeddings.py) and the documentation checks passed, and the comparison ran against the synthetic fixture. The device measurements are pending.

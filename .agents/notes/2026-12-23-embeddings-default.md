# Turn embeddings on by default

The [measurements](../../docs/architecture/embeddings.md#results) on Apple M5 Pro met the tolerance the maintainer had approved, with no visible cost for generation while the service was idle. `embeddings.enabled` is now true by default, and [EMBED-01](../investigations/embed-01.md) records the evidence.

The policy check no longer rejects equal main and embeddings addresses. With the new default it would have refused to start a service whose main address was already port 8081. The daemon reports the conflict and serves the route on the main address, as for any taken port.

The measurements ran at `ee2c427`. The [short prompt change](2026-12-23-short-prompts.md) came later and its device checks are pending. This change merges only after they pass.

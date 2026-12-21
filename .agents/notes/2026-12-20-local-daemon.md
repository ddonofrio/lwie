# Serve text through the local daemon

Implemented the [local daemon](../../daemon/README.md) with one resident SDK engine, a bounded queue, streaming HTTP, separate permissions and private model control. Four Rust unit tests and four service tests passed with the [synthetic module](../../scripts/fixture/README.md), including two profiles, disconnects and persisted policy. Device and client timings remain separate.

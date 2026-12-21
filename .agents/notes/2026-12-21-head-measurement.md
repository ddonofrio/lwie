# Exercise the prediction head in both benchmark adapters

Added [fixed-depth measurement](../../benchmarks/omnicoder-mtp.md#measure-four-token-proposals) as an opt-in benchmark build. Used stock draft-mtp and the native LWIE greedy verifier with the verified external head. Verified both visits against 16 ordinary output IDs and bytes. Reconciled proposed, accepted, rejected, fallback and bonus counts. Ran the adapter suite, ten compute head checks, five feature-enabled module checks and the SDK example check.

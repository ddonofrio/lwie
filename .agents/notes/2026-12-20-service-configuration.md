# Separate service permissions from model settings

The [service design](../../docs/future/serving.md) gave operators separate controls for discovery, inference and model management. The SDK administration interface covered effective values, runtime overrides and explicit persistence. We traced a public catalog with protected inference and checked the local links. The running service still needed its integration tests.

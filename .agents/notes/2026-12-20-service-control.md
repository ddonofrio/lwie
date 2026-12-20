# Separate local service control from inference

Added an optional [service client](../../control/README.md) for SDK users. Tested per-operation authentication, private storage, settings round trips and preservation of the saved policy after validation errors. The transport uses the local operating system account for administrative authority.

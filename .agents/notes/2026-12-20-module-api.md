# Establish the native module interface

The [V1 boundary](../../module-api/src/lib.rs) kept buffers with their owner and carried token slices directly. The [lifetime test](../../module-api/tests/lifetime.rs) first failed to compile against the empty interface. It then verified a single live instance, cancellation, explicit release and drop. The workspace tests and Clippy passed.

# Developing the SDK

Follow the [project checks](../DEVELOPMENT.md) and [module acceptance criteria](../modules/DEVELOPMENT.md). Run `cargo test -p lwie`. Use an instrumented fixture to check residency, ordering and failures independently of device availability. Run the [examples](README.md) separately on the supported hardware.

Resolve module and profile before allocating weights. Keep module calls synchronous and retain each library through its last instance. Use a single native call per request with borrowed input and output buffers. Preserve exact IDs, stop reasons and decoded bytes across the boundary. Keep serving policy and client controls in their own components.

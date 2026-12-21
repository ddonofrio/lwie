# Parallel measurement tools

The [measurement method](../method.md) explains the separate capacities and lane counts. The [reproduction guide](../reproduce.md) gives the build, replay and verification commands.

- [Series driver](series.py) runs each native arm and records the first and reset visits.
- [Evidence tool](evidence.py) validates and reproduces the parallel release.
- [Stock adapter](stock/README.md) defines the llama.cpp adapter's native batch events and acceptance checks.

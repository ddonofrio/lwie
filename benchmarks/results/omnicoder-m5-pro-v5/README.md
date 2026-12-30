# Qwen3.5 of the beta beside llama.cpp

This folder holds the fourth OmniCoder-9B Q8_0 study on Apple M5 Pro. It measures the LWIE beta and stock llama.cpp side by side: one revision of LWIE, two mirrored rounds, speed and memory in the same processes. [Issue #283](https://github.com/ddonofrio/lwie/issues/283) defines the request.

- [Report](report.md): LWIE 0.59.3-beta at `49b680a8`, 192 processes of 30 December 2026, none refused
- [Method](method.md): what runs, in which order and from which starting condition
- [Reproduction](reproduce.md): the commands for the device run and the offline rebuild
- [Maintenance](DEVELOPMENT.md): how to change and test the scripts

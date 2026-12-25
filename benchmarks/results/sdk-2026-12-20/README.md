# OmniCoder loaded-request verification

Apple M5 Pro · macOS 27.2.1 · Rust 1.100.1 · release builds · one resident instance. Its speed report was [withdrawn](../README.md#speed-is-being-measured-again) on 25 December 2026.

The check compares an integrated library with the standalone implementation of the same Metal computation: OmniCoder Q8_0, 100,000 prompt IDs, 102,400 context capacity, greedy generation and 1,024 output IDs. Each process serves a first request and a second one after the native reset. A denotes the original standalone reference, B the first extracted SDK with its pinned module, D the final SDK and C the final CLI-loaded service through a loopback streaming HTTP client. [SDK-01](../../../.agents/investigations/sdk-01.md) holds the open question about latency.

## Output checks

32 visits and 32,768 token IDs matched. Every candidate visit also matched the 3,348 reference bytes. Decoded byte SHA-256 is 6a1074b7dfe5cd640718d194976c9d0ec2d5780a93d5b76de299ec67d5a13951.

The original source pin is ab2806bc646bdbf671cd967e6bdfe314146e8cdf. The final binaries come from 3a35dd7dd7cb5f90914b77bc0e8b96637103d7d3. The [input checksums](pins), [intermediate hashes](pinned.sha) and [release hashes](final.sha) record the actual artifacts.

## Peak memory by process

OS values come from /usr/bin/time -l on the process owning the weights, including setup and both visits. The HTTP client runs separately. The original process consumes prepared IDs. The SDK and daemon also hold a tokenizer. Metal values cover the native device allocations.

| Process | Peak RSS, MiB | Peak footprint, MiB | Metal after first request, MiB |
| --- | ---: | ---: | ---: |
| aa-first | 4588.062 | 13231.898 | 12899.656 |
| aa-second | 7061.656 | 13231.398 | 12899.656 |
| visit-1A | 5149.734 | 13231.242 | 12899.656 |
| visit-2B | 7392.906 | 13291.164 | 12899.656 |
| visit-3B | 6877.812 | 13291.023 | 12899.656 |
| visit-4A | 7019.234 | 13231.226 | 12899.656 |
| visit-5B | 6953.250 | 13291.211 | 12899.656 |
| visit-6A | 7332.016 | 13251.461 | 12899.656 |
| visit-7A | 7396.938 | 13231.539 | 12899.656 |
| visit-8B | 7069.203 | 13290.929 | 12899.656 |
| final-1C | 6785.516 | 13303.008 | See ready snapshot |
| final-2D | 7823.609 | 13291.805 | 12899.656 |
| final-3A | 7856.094 | 13231.461 | 12899.656 |
| final-4A | 7197.641 | 13231.539 | 12899.656 |
| final-5D | 7679.828 | 13290.929 | 12899.656 |
| final-6C | 7621.672 | 13302.492 | See ready snapshot |

## Data

[Measurements](visits.csv), [per-token delivery timestamps](visits.jsonl.gz) and the synthetic [isolated call results](boundary.csv) of the [V1 boundary experiment](../../../module-api/examples/boundary.rs). The archive holds one JSON line per visit with monotonic times relative to request start. Input and output content, local paths and raw logs stay on the test machine.

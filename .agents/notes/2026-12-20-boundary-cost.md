# Measure V1 dispatch separately from inference

Added a [matched call experiment](../../module-api/README.md#measure-the-call-boundary) and tested identical output sequences. Across 32 local blocks on Apple M5 Pro, median V1 overhead was 2.26 µs per synthetic request with 1,024 callbacks. The block differences ranged from 1.10 to 3.98 µs. Full device and service latency require separate comparisons.

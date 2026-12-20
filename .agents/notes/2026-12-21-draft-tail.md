# Check MTP proposals against remaining output slots

The [benchmark validator](../../benchmarks/tools/metrics.py) now checks each draft against the remaining generation budget. A correction can leave room for another shorter proposal. The [guide](../../benchmarks/omnicoder-mtp.md) gives an example. The [regression cases](../../benchmarks/tests/test_draft_tail.py) cover repeated corrections, partial acceptance, early stops and bonus tokens. All 32 offline benchmark tests passed.

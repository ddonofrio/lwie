# Time engines on a Mac that keeps its speed

The maintainer asked for a reliable way to measure after the same binary gave different times on one Mac. [TESTBED-01](../investigations/testbed-01.md) found the cause: the GPU slows down at about 101 °C before the automatic fan speeds up, and macOS gives no warning.

Added [steady.py](../../benchmarks/tools/steady.py) and its helper [steady.c](../../benchmarks/tools/steady.c). They hold the fan at its maximum for a session, record the GPU clock, power, temperature and fan during each process, and refuse the runs that slowed down. The [guide](../../benchmarks/steady.md) states the rule, and the standing orders, the research method and the benchmark guides now require it.

Validation: [fourteen tests](../../benchmarks/tests/test_steady.py) judge recorded samples and check the start conditions. On the Mac, after `kill -9` of the program that held the fan, macOS had it back within 5 s.

An earlier form limited the share of slow samples. The limit on the mean clock replaced it after it refused replies of Splash for short dips in a cool GPU.

Open: the runner of the [standard matrix](../../benchmarks/tools/runner.py) still starts processes without the testbed. The repeated Qwen3.5 study connects it.

# Keep the memory of Qwen4 resident through pauses

A thread of the device layer asks every 500 ms for all buffers to stay resident ([issue #136](https://github.com/ddonofrio/lwie/issues/136), [QWEN4-58](../investigations/qwen4-58.md)).

## Decisions

- **The request repeats while commands run and for 10 minutes after the last one.** Metal keeps one request for about two seconds only. After a pause of 60 s the first step takes 26 to 47 ms, against 127 to 141 without the thread. While another program takes 3 GiB it takes 0.1 to 0.2 s, against 1.8 to 6.0. The usual step is level.
- **It costs 6% to 7% of one core while the engine is idle**, for those 10 minutes. Then the thread sleeps until the next command, and the system can take the memory back.
- **The thread holds no reference to the device**, so it ends when the last buffer and the device are gone.
- **The residency set stays on the queue.** Without it the usual step took 0.01 to 0.15 ms more in every round. `Device::attach` takes it off for measurements.
- **The replay of a pass can take another order** ([QWEN4-65](../investigations/qwen4-65.md)). A pass pays 0.9 to 1.1 ms for its changes of kernel. The arms that tried to win it back lost, so they are out of the code.
- **The next mix can add plain rows** (`Form::plain`), where the mixes norm the streams first. In a whole pass that loses up to 8 rows and wins 0.16 ms at 16, so no size takes it yet.

## Validation

The device tests pass on the Mac mini at `11dffa66`, and those of the engine and the verify pass in the CPU emulation.

## Open work

Slower requests, which may cost less processor time. The mixes at 12 rows, because one kernel serves 9 to 16. The cost of each kernel by itself.

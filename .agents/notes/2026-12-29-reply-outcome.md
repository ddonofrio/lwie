# Tell every client how its reply ended

Issue [#275](https://github.com/ddonofrio/lwie/issues/275), points 3 and 7.

## Problem

The end or error of a generation went through the same queue of 256 events as its tokens, with a send that gives up when the queue is full. A client that read slower than the model wrote could get a stream without its final event, or a body cut short.

## Change

- The worker sends the outcome once through a one-shot channel of its own. It never waits for a client.
- `worker::Events` joins both for the readers: the queued tokens first, then exactly one end or error. A worker that goes away gives "Generation stopped", with status 500 before the headers.
- A reply whose last piece did not fit in the queue now reports the error. With a stop text, or with a module that had finished anyway, it used to report a complete reply with that piece missing.
- Each token takes the same path as before: one check for a gone client and one send that never waits.
- The Qwen4 status in the hardware index points to the module's own page, and so does the architecture index.

## Checks

The [daemon tests](../../daemon/src/tests.rs) fill the queue on purpose for the three routes, with and without streaming. The [service test](../../scripts/service_test.py) uses a real client that does not read until the generation is over. It fails without this change.

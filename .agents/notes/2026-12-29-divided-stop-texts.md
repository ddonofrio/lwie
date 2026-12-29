# Find a stop string however the text is divided

[Issue 287](https://github.com/ddonofrio/lwie/issues/287). The daemon's tests of stop strings used a queue of two tokens, so they mixed the match with a full queue. A [new test](../../daemon/src/tests.rs) gives the queue room for every piece. It sends five replies whole, divided in two at each byte, also inside a character, and byte by byte. The visible text and the reason to finish are the same each time. With the worker that holds back no start of a stop string, the test fails: "xé!z" arrives whole.

The tests of a full queue and of a client that leaves stay.

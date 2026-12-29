# Give each failure of the daemon a kind

Issue [#275](https://github.com/ddonofrio/lwie/issues/275), point 6, first step.

## Problem

The daemon chose the status and code of a failure from its text or from its timing. Any first error of a generation answered 400, a stopped worker answered "queue is full", and embeddings matched an English prefix of their own.

## Change

- `worker::Failure` holds a kind and a message. The kind is set where the failure starts, and one table in `http.rs` turns it into status, type and code for chat, completions, Responses and embeddings.
- SDK and module errors still arrive as text. `Failure::classify` is the one place that reads it. An unknown error is a refusal before the first token and an internal failure after it. For embeddings an unknown error stays internal, as before.
- The [service guide](../../daemon/README.md#lifetime-and-capacity) lists the table.

## What a client sees change

- A stopping daemon and a model replaced while the request waited answer 503 with the code `unavailable`. They used to answer 429, 500 or 400.
- A client that fell behind reads the code `cancelled` in place of `server_error`.

A kind exists only on failure, so a reply that succeeds does the same work as before.

The second step, a kind across the module boundary, comes after the beta series.

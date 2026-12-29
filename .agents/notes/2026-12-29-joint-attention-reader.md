# Read the Qwen3.5 caches once for all the rows of a pass

Issue [#63](https://github.com/ddonofrio/lwie/issues/63), investigation [ATTN-03](../investigations/attn-03.md).

## Problem

With the prediction head loaded, a pass of several rows read the whole K/V cache once for each row. The reader that shares the read rounds queries to FP16 and stays off there.

## Change

- `attention_rows.metal` holds a reader that shares one read between the rows and keeps the operations of the split reader in their order.
- `ChunkedReader::Joint` selects it from the first chunk on, for two rows or more. `Auto` does not, so the served engine keeps its dispatches and outputs until the device has timed it. Each load compiles five more pipelines.

## Checks

The dispatch has a unit test. The Swift check of the chunked reader now compares the joint one bit for bit, and passed on the M5 Pro in all 49 cases. An ignored check compares and times whole passes. It has not run yet.

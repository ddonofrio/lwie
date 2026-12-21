# Check reference tokens through the HTTP stream

Added the [service replay procedure](../../daemon/DEVELOPMENT.md#replay-a-loaded-request). Tested byte and ID mismatches independently and verified split UTF-8 output, accounting and completion against the synthetic service. The client includes JSON encoding, transport, queueing and stream parsing in each visit.

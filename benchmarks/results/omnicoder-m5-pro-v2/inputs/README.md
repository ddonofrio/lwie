# Prompts and stock replies

[First study](../README.md)

The workloads of the OmniCoder studies as JSON lists of token IDs. The [manifests](../data/evidence/m5-omnicoder-v2/experiment.json) pin each file by digest, and the runners of the [later studies](../../README.md) copy them to their work folder.

- `individual` has the prompts of one request, and the replies of llama.cpp that the output check compares.
- `pair` has the two requests of 50,000 tokens, and `scale` the requests of 10,000 tokens that run at once.

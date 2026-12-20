# Serve stateless Responses and test the OpenAI client

Added the [text Responses route](../../daemon/README.md#text-responses) with full and streamed replies. Ran the event-order, credential and output-limit cases with a temporary daemon, then checked all four API families with the [OpenAI Python client](../../scripts/openai_client.py) 3.2.0 and the synthetic module.

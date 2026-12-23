# Assign design and approval to the most capable model

The maintainer asked for the project's way of working with agents to be written into the repository. The most capable model available designs each feature, writes its ticket and approves the resulting pull request, preferably as the same agent, which has the context. The general-purpose model writes the code and the documentation. Every pull request gets a peer review because this development is sensitive.

The guide describes roles and names one pair of models per provider as an example. The pairs were checked on 2026-12-23 against the model pages of [Anthropic](https://platform.claude.com/docs/en/models/overview), [OpenAI](https://learn.chatgpt.com/docs/models) and [Google](https://ai.google.dev/gemini-api/docs/changelog). Google's changelog calls Gemini 4 Argon its most capable model, so the Google pair uses Argon in place of the Gemini Pro first suggested.

The [development guide](../../DEVELOPMENT.md#design-implementation-and-review) owns the workflow of a change, so the method has its section there, linked from the steps that start a change and submit it. The peer review applies to every change, so the fourth [standing order](../../AGENTS.md) states it and links to that section. The existing condition that the maintainer authorizes each merge stays as it was. The version moves to `0.2.2-alpha`.

Validation: `./scripts/check` on Linux. The change is editorial and runtime behavior stays the same.

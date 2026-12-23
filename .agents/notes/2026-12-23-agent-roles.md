# Record who designs, implements and reviews

The maintainer asked for the project's way of working with agents to be written into the repository. Fable designs and creates the tickets, Opus implements them, and Fable reviews their pull requests, preferably the same agent that designed them. Every pull request gets a peer review because this development is sensitive.

The [development guide](../../DEVELOPMENT.md#design-implementation-and-review) owns the workflow of a change, so the method has its section there, linked from the steps that start a change and submit it. The peer review applies to every change, so the fourth [standing order](../../AGENTS.md) states it and links to that section. The existing condition that the maintainer authorizes each merge stays as it was. The version moves to `0.2.2-alpha`.

Validation: `./scripts/check` on Linux. The change is editorial and runtime behavior stays the same.

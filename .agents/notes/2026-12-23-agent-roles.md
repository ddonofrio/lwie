# Divide agent development by role

The maintainer asked for the project's way of working with agents to be written into the repository. The most capable model available designs each feature and writes its ticket on GitHub. The general-purpose model writes the code, the documentation and everything else, and opens the pull request. The pull request goes back to the same model that wrote the ticket, so that it keeps the context, and that model approves the work or leaves its notes. Every pull request gets a peer review because this development is sensitive.

The guide explains the method by role. It names models only as examples, in the sentence that introduces each role.

The [development guide](../../DEVELOPMENT.md#design-implementation-and-review) owns the workflow of a change, so the method has its section there, linked from the steps that start a change and submit it. The peer review applies to every change, so the fourth [standing order](../../AGENTS.md) states it and links to that section. The existing condition that the maintainer authorizes each merge stays as it was. The version moves to `0.2.2-alpha`.

Validation: `./scripts/check` on Linux. The change is editorial and runtime behavior stays the same.

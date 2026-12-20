# Development log

Each substantive change has one dated note in this folder. Use `YYYY-MM-DD-short-topic.md` and a descriptive heading. Write in English and in the past tense. Record the motivation, outcome, validation and open work. Link to the implementation, tests, decisions and relevant experiment. Use the commit containing the note as its revision and add the pull request link when available.

Add the note and its index entry with the change. Preserve previous decisions and correct factual errors explicitly. Put current behavior in the relevant guide.

- [Establish LWIE's contribution rules](2026-12-20-project.md)
- [Define the first local session](2026-12-20-first-run.md)
- [Specify local model selection and replacement](2026-12-20-model-lifecycle.md)
- [Distinguish client exit from releasing a model](2026-12-20-terminal.md)
- [Specify local lookup and authenticated client requests](2026-12-20-client-contract.md)
- [Separate service permissions from model settings](2026-12-20-service-configuration.md)
- [Keep local inputs and build products private](2026-12-20-workspace.md)
- [Document performance research for module authors](2026-12-20-research.md)
- [Add local checks, Git hooks and CI](2026-12-20-checks.md)
- [Establish the Qwen3.5 compute library](2026-12-20-compute.md)
- [Establish the native module interface](2026-12-20-module-api.md)
- [Package the Qwen3.5 module as a native library](2026-12-20-qwen-module.md)
- [Keep chat roles and system instructions in order](2026-12-20-chat-turns.md)
- [Open a model through the public SDK](2026-12-20-embedded-sdk.md)
- [Separate local service control from inference](2026-12-20-service-control.md)
- [Serve text through the local daemon](2026-12-20-local-daemon.md)
- [Start a local model and attach a console](2026-12-20-terminal-client.md)
- [Preserve the active model through configuration checks](2026-12-20-preflight.md)
- [Make prompt width and chunked reader settings local to each model](2026-12-20-reader-controls.md)
- [Serve stateless Responses and test the OpenAI client](2026-12-20-text-responses.md)
- [Check reference tokens through the HTTP stream](2026-12-20-http-replay.md)
- [Refresh module discovery while a model is resident](2026-12-20-refresh.md)
- [Measure V1 dispatch separately from inference](2026-12-20-boundary-cost.md)
- [Test terminal choices and model release during streaming](2026-12-20-terminal-choice.md)
- [Use Lwie as the project name outside the pronunciation guide](2026-12-20-project-name.md)
- [Explain the unique profile check and how to retry](2026-12-20-unique-profile.md)
- [Distinguish serialized replacement from planned concurrent retirement](2026-12-20-replacement-lifetime.md)
- [Define the bytes used to identify a GGUF profile](2026-12-20-header-identity.md)

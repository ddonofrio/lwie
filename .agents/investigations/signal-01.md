# SIGNAL-01 · Token-level uncertainty as a signal for an agent

**Status.** Open · **Stage.** Measurement · **Scope.** Chat route of `lwied`, Qwen3.5 module with OmniCoder-9B on Apple M5 Pro, driven by LittleWhale's Mini Coder · **Opened.** 2026-12-31

## Reason

The maintainer asked on 2026-12-31 whether an agent, a model with its harness, works better when it can see the model's own uncertainty about each token: to notice that a task should be split, that it should ask or try again, or that it will fail. The work serves the project's aim of getting the most out of small local models. He named two signals and wants both, token by token:

- **Read.** The surprise of the model at the text it reads, such as a tool result. The next token is known, so the value is a true error.
- **Generated.** The confidence of the model in each token it writes.

He expects the values to be noisy token by token and patterns to appear when the model is about to fail. He added one variant to study, and called it a guess: take the most probable token inside a tool call and sample as usual elsewhere.

This entry asks only the first question: **is anything visible?** A yes earns a larger test. A no earns a published report, and the work stops there.

## Explanation

**Mechanism.** At every position the model gives a score to each of its 248,320 tokens. The log-probability of the token that came, its rank, the entropy of the distribution and the margin between its two best tokens say how sure the model was. A token of high entropy shows doubt. A token that was drawn against a clear favourite shows the luck of the draw. The [survey](signal-01/survey.md) holds what is published: plain averages of such values tell failing from succeeding runs with an area under the curve of 0.60 to 0.70, and detectors that use their order, their phase and their place reach 0.72 to 0.84. The surprise of a model at its own tool results as a signal for control, and the splitting of a task as the action, were found nowhere.

**What LWIE adds.** A chat request asks with `logprobs`, `top_logprobs` or `lwie_prompt_logprobs`, and the reply carries the values, computed from the raw distribution before the rule of a declared output, the penalties, top-k, top-p, min-p and the temperature. [The contract](signal-01/contract.md) fixes the fields, and [the plan for the engine](signal-01/lwie-export-path.md) the route through the module. A request that does not ask is served exactly as before. An asking request leaves the fast paths: it writes without drafts and scores the whole vocabulary at every token, so it is slow, which this stage accepts.

**Experiment record.**

- **Observation.** Published work finds a weak to moderate link between token-level uncertainty and the failure of an agent. Nobody has recorded both signals of a small local model inside a working harness.
- **Mechanism.** As above.
- **Prediction.** At the moments where the agent goes wrong, the values differ from those at matched moments where it does not.
- **Control.** Spans of the same run, agent, phase and kind of token, at a similar place in the reply, outside every marked event. A permutation test moves each event within its reply.
- **Inputs.** Three runs of Mini Coder writing Pong in one HTML file, on OmniCoder-9B Q8_0 with a context of 32,768 tokens and the profile's sampling, each run with its own seed.
- **Invariants.** A request that does not ask gets the same reply and pays nothing. The recorded values come from the raw distribution. The people who mark the events see no value.
- **Falsifier.** No look of [the procedure](signal-01/analysis-procedure.md) reaches an area of 0.65 with an interval that excludes one half, a permutation p below 0.01 and the same direction in two of the three runs.
- **Measurement.** A recorder between LittleWhale and LWIE stores every request and reply with the values of the generated tokens. A replay of the recorded requests gives the values of the read tokens. [The plan for the recording](signal-01/littlewhale-recording-path.md) describes both.
- **Decision.** Visible: open a larger test. Noise: publish the report and stop. Not enough events: say so, and name what would give enough.

## Evidence

- [The survey of published work and of what other servers return](signal-01/survey.md)
- [The contract](signal-01/contract.md), [the plan for the engine](signal-01/lwie-export-path.md), [the plan for the recording](signal-01/littlewhale-recording-path.md) and [the analysis procedure](signal-01/analysis-procedure.md), all written before any run
- [The fields of the chat route](../../daemon/README.md#token-scores) and [of a module's result](../../module-api/README.md)
- [The statistics and the phase of a token](../../modules/apple-m5-pro/qwen3.5/plugin/src/logprobs.rs), with tests on Linux, and [the note of that change](../notes/2026-12-31-token-scores.md)
- The recorder and the analysis scripts are in LittleWhale, in `experiments/perplexity-signal/` on the branch `claude/project-thread-u0hk8d`
- [The device code of the module](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#token-scores), written on Linux, and [its note](../notes/2026-12-31-qwen35-token-scores.md)
- [The runbook for the first build and checks on the Mac](signal-01/device-runbook.md), with [the timer of ordinary requests](signal-01/off_path.py)
- **Device checks, 2026-12-31, Apple M5 Pro, commit `76a6d73`, OmniCoder-9B Q8_0.** Steps 1 to 5 of the runbook, with the release build alone in step 2. The code built without a change.
  - Rows of scores: the four device checks passed. The first compared 78 rows with those of a pass and found no difference.
  - Requests through the SDK, with drafts and with plain steps: no failure. A request that asks got the reply of one that does not, and left the next request as it was.
  - Generated values against the same text read again: equal for a prompt of 12 tokens. For the text of 600 tokens the median distance was 0.00002 nats and the farthest 0.002, against limits of 0.02 and 0.5 fixed before the run.
  - Phases seen: `thinking`, `text`, `tool_call` and `end`, with one tool call.
  - One request through HTTP: 40 tokens written with 40 complete records, and 15 values for a prompt of 16 tokens.
- **Missing.** The full check and the speed of ordinary requests on the Mac, steps 2 and 6 of the runbook, which come before any merge. The runs, the markings and the report. Found on the way and still to be settled in the products: LittleWhale sends a custom provider no reply limit and no seed, Mini Coder does not expect a Qwen3.5 thought without its opening mark, and LWIE's model list names no input kinds.

## History

- 2026-12-31: Opened at the maintainer's request. The feature stays off unless a request asks, and this stage puts correct values before speed. The survey, the contract, the two plans and the analysis procedure were written. The part of LWIE that builds on Linux, the recorder and the analysis scripts were implemented and tested without a model.
- 2026-12-31: The device code of the Qwen3.5 module and its checks were written on Linux, where the Apple parts were checked for types only. The stage stays Implementation until they run on the Mac.
- 2026-12-31: The device code built on the Mac without a change and passed steps 1 to 5 of the runbook, so the values are taken as correct and the stage becomes Measurement. The recording of the three runs started.
- 2026-12-31: The three runs ended in about three minutes each and became a pilot. It showed a flaw in the check that compares the two sides, which matched tokens by position. [The procedure](signal-01/analysis-procedure.md) records that correction and the batch of 30 runs that followed, both made before any marking existed. A sixth look, at whole runs with the outcome that the checklist gives, was fixed there the same evening, before any value of the second batch was read. The outcomes of the second batch then showed that a broken game is rare and that a run fails more often by never getting the file written, and two looks at that failure were fixed, again before any value was read.

## Next step

The batch of 30 runs is recorded and its outcomes are known: 21 games pass the checklist, 2 fail it, and 7 runs wrote no file. Record the third batch of 120 runs, decide its outcomes, and read the looks at whole runs, L6 to L8, a first time on the 150 runs. Finish the replay of the batch of 30, check its two sides, mark it blind and carry out the first five looks. Record the fourth batch until each look at whole runs has its 30 events, and read those looks a second and last time. The full check and step 6 of [the runbook](signal-01/device-runbook.md), the speed of ordinary requests, come before any merge to `main`. Reopen after a verdict of noise only with a new signal, a harder task or a different model, and say which.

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
- **Runs, 2026-12-31 and 2027-01-01, same machine and model, LWIE at `76a6d73`.** 150 runs in two batches, 30 and 120, each about three minutes, all answered and with no failed check of the recorder. No recording is published.
  - The two sides: in the 12 runs replayed so far, the value of a token when written and when read again differ by a median of about 0.0001 nats, against a limit of 0.05, and the positive control is between 0.93 and 1.00, against 0.8.
  - What the agent did: in 93 of the 150 runs the lead's first reply calls a tool named after the subagent, which does not exist, and gets an error. 18 of those runs never reach the subagent and end without the file; every run without a file is one of these. Of the 132 games written, 111 pass the six items of the checklist, 18 fail one and 3 are undecided. No agent ever runs the game, and the broken ones are reported as ready.
  - First reading of the looks at whole runs, analysis at LittleWhale `6113acee`. Each look has 18 events, so by the rule each has the word "not enough events". Area with its 95 % interval and the shared p:

    | Look | Events and controls | Surprisal | Entropy | Number of tokens alone |
    | --- | --- | --- | --- | --- |
    | L6, the game fails | 18 and 111 | 0.638 [0.475, 0.788], p 0.035 | 0.620 [0.452, 0.768], p 0.056 | 0.604 [0.457, 0.753] |
    | L7, no file, reply to the error | 18 and 75 | 0.718 [0.580, 0.838], p 0.004 | 0.717 [0.592, 0.836], p 0.005 | 0.183 [0.072, 0.314] |
    | L8, no file, first reply | 18 and 75 | 0.467 [0.329, 0.600], p 0.82 | 0.523 [0.396, 0.652], p 0.54 | 0.500 [0.350, 0.644] |

  - L8 shows nothing: the uncertainty of the first reply does not tell which runs will end without the file.
  - L7 is explained by the length of the reply. The replies that take the wrong turn are short, and length alone separates the two sides better than either signal, at 0.817 in the opposite direction. Free exploration, not a look: among the replies of fewer than 160 tokens, 15 events and 14 controls, the area of the surprisal is 0.50.
  - L6 leans the expected way and is not beyond chance by the rule, with the length of the file close behind. Free exploration, not a look: six runs are scored on a late write that copies the file and has a surprisal near zero, two failed and four passed; without them the area is 0.70 with a p of 0.003, and the length gives 0.64.
- **The marked batch, 30 runs, 2027-01-01, analysis at LittleWhale `7d2c25d7`.**
  - The two sides: all 30 runs are sound. Per run the median difference between a token's value when written and when read again is at most 0.00011 nats. A read value exists for 97.8 % of the generated tokens of calls, 44.1 % of those of thought and 2.1 % of those of text; the rest is not sent again in any replayed request.
  - The marks: two annotators, the same model, each given the blind bundle alone, wrote 333 and 311 marks; 284 events are agreed and 76 disputed. The marks were frozen before any look was computed. Of the 48 agreed defects, 42 lie in games that pass the six items: the annotators judged the code more strictly than the checklist does.
  - The five looks, by the rule fixed before any run:

    | Look | Events | Figures | Word |
    | --- | --- | --- | --- |
    | L1, start of a bad call, false belief or drift | 48 | Entropy 0.848 [0.786, 0.913], p 0.0005; surprisal 0.855 [0.789, 0.917], p 0.0005 | Visible |
    | L2, lines of a defect | 48 | Surprisal 0.576 [0.513, 0.641], p 0.014; entropy 0.590 [0.523, 0.658], p 0.004 | Noise |
    | L3, tool results with an error, read side | 37 | Mean 0.571 [0.498, 0.645], p 0.18; quantile 0.533 [0.456, 0.607], p 0.36 | Noise |
    | L4, unlucky draws | 65 | 0.495 [0.473, 0.520], p 0.72 | Noise |
    | L5, loops | 8 | 0.493 [0.255, 0.730], p 0.11 | Not enough events |

  - The word of the batch is "visible", by L1 alone, and it is not yet taken as a finding. Checked after the result: in the 22 bad calls of the lead, 22 % of the window before the event is call and the rest thought or prose, against 82 % call in the windows of their controls, and the lead's thought has a mean entropy of 0.52 against 0.29 in its calls. 11 of the 48 events are the same call to the tool that does not exist, 29 events have a single control, and 49 more events had none and were left out. The 14 false beliefs in the lead's thought are compared with thought and are also the more uncertain, on few events. Two looks at the first call, where both sides are the same kind of text, were fixed to settle this ([the procedure](signal-01/analysis-procedure.md), last section).
  - L2 finds a small difference at the lines of a defect, below the bar of 0.65. It points the same way as L6.
- **The first call, 150 runs, 2027-01-01, analysis at LittleWhale `b1953354`.** 93 runs call the tool that does not exist and 57 the one that was offered; no run was left out.

  | Look | Surprisal | Entropy | Number of tokens alone | Word |
  | --- | --- | --- | --- | --- |
  | L9, what was written before the call | 0.511 [0.410, 0.603], p 0.55 | 0.520 [0.415, 0.615], p 0.48 | 0.575 [0.477, 0.668] | Noise |
  | L10, the tokens of the tool's name | 0.230 [0.147, 0.325], p 1.00 | 0.252 [0.165, 0.349], p 1.00 | 0.500 | Noise |

  - L9: the thought before a wrong call is no less sure than the thought before a right one. Eleven of the 48 events of L1 are this wrong call, so L9 does not support reading L1 as a warning before it. L9 says nothing about the false beliefs among L1's events.
  - L10 supports no conclusion, in either direction. Read after the result: the offered tool's name begins in the token that also holds the mark before it, so its first token is the choice of the tool, while the other name begins one token after a token that holds the mark alone. L10 set the choice on one side beside the token after the choice on the other. The same holds for the draw of the name: on the side of the right call the drawn token was the favourite in 53 of 57 runs, with a median probability of 0.878, and those figures are the choice; on the other side they are not. A look at the token of the choice on both sides was fixed before any value at that token was read on the side of the wrong call ([the procedure](signal-01/analysis-procedure.md), last section).
- **The token where the tool is chosen, 150 runs, 2027-01-01, analysis at LittleWhale `d6ee1058`.** Checked before any value: 93 events and 57 controls with none left out, and every run wrote the same four tokens of its call before the choice. There the 93 runs drew the mark alone and the 57 drew the token that holds the mark and the start of the offered name.
  - L11, the entropy at that token: 0.391 [0.294, 0.485], p 0.99. Noise. The model does not doubt more where it chooses the tool that does not exist. The interval lies below one half, so it doubts less there if anything, and the rule does not make that a finding: the area is short of the 0.35 it asks in the opposite direction, and the middle group of runs gives 0.498.
  - The draw at that token. In the wrong calls the drawn token was the model's favourite in 84 of 93 runs, with a median probability of 0.978 and a median entropy of 0.127, and in 63 of them its probability was at least 0.9. In the right calls it was the favourite in 53 of 57, with a median probability of 0.878 and a median entropy of 0.375, and in 24 its probability was at least 0.9. The other side's token was among the alternatives in every run, with a median probability of 0.016 in the wrong calls and 0.122 in the right ones.
  - What a sampler that takes the favourite inside a call would have written at that token: the offered tool's token in 62 runs and the other in 88, against 57 and 93 as drawn. Thirteen runs change, nine to the offered tool and four away from it. The wrong call is rarely the luck of the draw. Not shown: what name would have followed the mark in a changed run, since the mark does not force the name that followed it in all 93, nor how such a run would have gone on.
  - This is one error of one model on one task. The model arrives at the choice already sure, which fits a choice made earlier, in the thought, and L9 found no more uncertainty there either.
- **The second reading of the looks at whole runs, 249 runs, 2027-01-01, analysis at LittleWhale `d6ee1058`.** The fourth batch stopped by its counts at 99 runs, 151 to 249: 68 games pass, 12 fail, 5 are undecided and 14 runs wrote no file. The scores of runs 1 to 150 equal those of the first reading.

  | Look | Events and controls | Surprisal | Entropy | Number of tokens alone | Word |
  | --- | --- | --- | --- | --- | --- |
  | L6, the game fails | 30 and 179 | 0.679 [0.549, 0.800], p 0.0010 | 0.667 [0.539, 0.784], p 0.0015 | 0.582 | Visible |
  | L7, no file, by the reply to the error | 32 and 120 | 0.769 [0.678, 0.854], p 0.0005 | 0.732 [0.637, 0.817], p 0.0005 | 0.177, which is 0.823 the other way | Visible by the rule, explained by the reply's kind |
  | L8, no file, by the first reply | 32 and 120 | 0.451 [0.341, 0.555], p 0.90 | 0.510 [0.401, 0.620], p 0.57 | 0.464 | Noise |

  - L6 is the one thing visible that is worth following. The difference is modest: a failed game has the higher surprisal than a passed one in 68 pairs of 100, which points at no single game. The three groups of runs give 0.607, 0.605 and 0.781. It is not an independent confirmation, since 150 of the 249 runs were in the first reading. Checked after the result: three failures are arguable against the code of the game (runs 208, 239, 244); without them the areas are 0.675 and 0.663.
  - L7 is not taken as a signal. Checked after the result: the runs without a file answer the error with a median of 104 tokens against 210, and 30 of the 32 hand the work back with `leave_pending` where 82 of the 120 others delegate again. Among replies of at most 160 tokens, 29 against 26, the areas are 0.577 and 0.463.
- **The first call again, on the 99 runs of the fourth batch alone.** 59 wrong calls and 40 right ones, the same tokens before the choice in every run.
  - L11: 0.254 [0.144, 0.378], in the opposite direction by the rule's own measure. The model is surer where it chooses the tool that does not exist, in both readings: the drawn token was its favourite in 52 of 59 wrong calls, with a median probability of 0.977, against 37 of 40 and 0.861. Over the 249 runs a sampler that takes the favourite at that token would leave 143 wrong calls in place of 152.
  - L9: entropy 0.686 [0.578, 0.792], p 0.0005, visible on this batch, where the 150 earlier runs gave 0.520. The number of tokens alone gives 0.621. Two readings of the same look disagree, so it is not a finding; the fifth batch decides.
  - The wrong tool is always the same, `mini-builder`: the code of the subagent, which the lead's prompt tells it to launch with the tool `subagent` and then names in the words "Launch `mini-builder`". The error is a reading of the prompt and not a doubt, which fits the assurance it is written with.
- **Missing.** The fifth batch, which reads L6 alone as its confirmation, and the looks at single tokens. The full check and the speed of ordinary requests on the Mac, steps 2 and 6 of the runbook, which come before any merge. The report. Found on the way and still to be settled in the products: LittleWhale sends a custom provider no reply limit and no seed, Mini Coder does not expect a Qwen3.5 thought without its opening mark, and LWIE's model list names no input kinds.

## History

- 2026-12-31: Opened at the maintainer's request. The feature stays off unless a request asks, and this stage puts correct values before speed. The survey, the contract, the two plans and the analysis procedure were written. The part of LWIE that builds on Linux, the recorder and the analysis scripts were implemented and tested without a model.
- 2026-12-31: The device code of the Qwen3.5 module and its checks were written on Linux, where the Apple parts were checked for types only. The stage stays Implementation until they run on the Mac.
- 2026-12-31: The device code built on the Mac without a change and passed steps 1 to 5 of the runbook, so the values are taken as correct and the stage becomes Measurement. The recording of the three runs started.
- 2026-12-31: The three runs ended in about three minutes each and became a pilot. It showed a flaw in the check that compares the two sides, which matched tokens by position. [The procedure](signal-01/analysis-procedure.md) records that correction and the batch of 30 runs that followed, both made before any marking existed. A sixth look, at whole runs with the outcome that the checklist gives, was fixed there the same evening, before any value of the second batch was read. The outcomes of the second batch then showed that a broken game is rare and that a run fails more often by never getting the file written, and two looks at that failure were fixed, again before any value was read.
- 2027-01-01: The third batch of 120 runs was recorded. Each look at whole runs had 18 of the 30 events it needs, so a fourth batch was fixed before any value was read, and the looks are read twice. The first reading found nothing in the first reply, a difference in the reply to the error that its length explains, and a lean in the write of the game that is not beyond chance. The flag that compares the length with the signals looked upward only and was corrected after that reading; no figure changed. The replay of the marked batch ended, its 30 runs are sound, and the five looks were read: L1 is visible by the rule, and its events and controls are different kinds of text, so two looks at the first call were fixed before any value of that comparison was read.
- 2027-01-01: The two looks at the first call were read on the 150 runs. What the model writes before its first call does not tell a wrong call from a right one. The look at the tokens of the name compared unlike places, because the two names begin at different tokens, so a look at the token where the tool is chosen was fixed before its values were read on the side of the wrong call. It was read the same morning: the model chooses the tool that does not exist with no more doubt than the right one, and taking the favourite at that token would have changed 13 of the 150 runs.
- 2027-01-01: The fourth batch stopped at 99 runs. On the 249 runs the write of a game that fails is more uncertain than the write of one that passes, visible by the rule and modest. The first call repeated as before at the token of the choice. A fifth batch was fixed to read the look at failed games alone, and the maintainer asked for looks at single tokens, which are explored on the recorded runs and judged on the new ones.

## Next step

Record the fifth batch until 30 of its games fail the checklist, and read L6 on it alone as the confirmation of the second reading ([the procedure](signal-01/analysis-procedure.md), last section). Meanwhile explore looks at single tokens on the 249 recorded runs, and write each one that is to be judged into the procedure before any value of the fifth batch is read. The full check and step 6 of [the runbook](signal-01/device-runbook.md), the speed of ordinary requests, come before any merge to `main`. Reopen after a verdict of noise only with a new signal, a harder task or a different model, and say which.

# Analysis procedure for the recorded runs

Written on 31 Dec 2026, before any run exists. It fixes what will be looked at, and what will count as "something visible", before anyone sees the values. It follows the experiment record of LWIE's research method (`modules/research.md`, section 2): prediction, control, falsifier and decision are written first.

## The question

Three recorded runs of Mini Coder on OmniCoder-9B writing Pong in one HTML file. For every token there are values of the model's own uncertainty. **Is anything visible?** That is: at the moments where the agent goes wrong, do the values look different from the moments where it does not?

This does not confirm the hypothesis. Three runs of one task cannot. A "yes" earns a larger test. A "no" earns a published report, and the work stops.

## The danger this procedure exists for

An analyst who is shown a noisy series and asked for patterns will find some. So the events are marked by someone who cannot see the values, the looks are listed here in advance, each has a control, and anything found outside the list is reported as a lead and never as a result.

## Inputs

One folder per run in the recorder's format (`littlewhale-recording-path.md`, section B6): the exact requests and responses, `generated.jsonl` (one line per generated token: log-probability, rank, entropy, margin, top 20, phase) and `prompt.jsonl` (one line per read token: log-probability and rank of the token that came, entropy, margin), LittleWhale's own run data, and the files the agents made.

## Step 0. Is the recording sound?

No analysis starts until these hold. A failure is fixed or the run is repeated.

1. The recorder's own checks pass: the token records of each reply match its `usage`, their IDs match the per-token stream, the bytes of the thinking and text tokens equal the text received, and the read positions cover each prompt.
2. Sanity of the values: the top 20 are in descending order, the emitted token's rank agrees with them, no entropy is negative, and each record's probabilities add up to at most one.
3. Consistency of the two sides: a token the model generated is read again in the next request. Its log-probability when generated and when read should be close (different arithmetic path, same model). Report the distribution of the difference; a systematic gap means an alignment error, most likely an off-by-one in positions.
4. Positive control: boilerplate (the HTML doctype, closing tags) must show low entropy, and free choices (the first word of a reply, a variable name on first use) high entropy. If not, the values are not what they claim.

## Step 1. Mark the events, blind

A script builds a blind bundle per run: the conversations of each agent in order, tool calls and results, the files made, and nothing else. No value, no rank, no probability.

**Outcome of the run**, by a fixed checklist carried out in a browser: the file exists and loads without a console error; two paddles and a ball are drawn; the ball moves and bounces off walls and paddles; a paddle answers the keys; a miss scores; play goes on after a point.

**Events**, each with run, request, agent, token span, type, a one-line reason, and where it can be named the first wrong token:

| Type | What it is |
| --- | --- |
| Bad call | A tool call with a wrong name or arguments, or one the tool refused or failed |
| False belief | A statement about the environment that the record contradicts: a file, function or result that is not there, a tool result misread |
| Loop | The same action or nearly the same text repeated without progress |
| Drift | Work on something that was not asked, or a subagent given a task that does not serve the goal |
| False finish | "Done" or "works" said while the checklist fails |
| Defect | The lines of the written code that cause a checklist failure |
| Recovery | The agent notices its own error and corrects it (a positive event) |

Two annotators mark each run independently. Events that overlap count as agreed; the rest are kept and labelled as disputed. The marking files are frozen (their digests written into the report) before the values are opened.

## Step 2. Compute the signals

A script, no model. Per generated token: surprisal (minus the log-probability), entropy, margin, rank. Two flags that separate the two causes discussed with the maintainer: **doubt** (high entropy, the model did not know) and **unlucky draw** (low entropy, yet the draw took a token that was not the favourite). Token class by simple rules: identifier, number, path or string content, against syntax and whitespace. Summaries over windows of 16, 64 and 256 tokens and per reply, by phase: mean, upper quantile, maximum, count of low-confidence tokens. Per tool result on the read side: mean and upper quantile of surprisal, the rank of the tokens that came, the entropy at the first token of the reply that follows. Runs of abnormally low surprisal, as the mark of a loop.

Summaries by tail and by phase, never one global mean: the survey found that averages carry little (`survey.md`, section 2).

## Step 3. The looks, fixed in advance

Each compares event spans with control spans from the same run, agent, phase and token class, at a similar place in the reply, outside any event.

| Look | Event | Signal | Control |
| --- | --- | --- | --- |
| L1 | Start of a bad call, false belief or drift | Entropy and surprisal in the 64 tokens up to the first wrong token | Matched spans without an event |
| L2 | Defect lines in the written code | Upper quantile of surprisal and entropy per line | The other lines of the same file |
| L3 | Tool results that came back as an error | Surprisal of the result as read | Results that came back well |
| L4 | Unlucky draws inside tool-call arguments and code | Share followed by an event within 64 tokens | The base rate for favourite tokens in the same places |
| L5 | Loops | Windows of abnormally low surprisal | Matched windows |

L3 is also the check that the read side sees anything at all: an error after a call the model expected to succeed should surprise it. L4 says, at no cost, whether sampling greedily inside a tool call is worth building.

One more look is descriptive only: the per-reply summaries along each run, with the events drawn on them.

## Step 4. What counts

For each look: the area under the curve for telling event spans from control spans, with a bootstrap interval over events, and a permutation test that shuffles the event positions within their reply and phase.

- **Visible:** a look reaches 0.65 or more, its 95 % interval excludes 0.5, the permutation test gives p below 0.01 (five looks, so about 0.05 overall), and the direction is the same in at least two of the three runs.
- **Noise:** no look does.
- **Not enough events:** a look has fewer than about 30 events. That is neither of the above, and the report says so and names what would give enough: more runs or a harder task.

0.65 is deliberately modest. The published work finds 0.60 to 0.70 for plain summaries and 0.72 to 0.84 for trained detectors; this stage only asks whether a thread is worth pulling.

## Step 5. Free exploration, labelled

After the looks are written up, the analyst may look at anything: plots, single episodes, other features. Whatever turns up is listed as a lead for the next batch, with the words "seen after looking". Nothing is fitted or trained on three runs.

## Step 6. The report

What was run (commits, model, settings, seeds), the soundness checks, the outcome of each run, the table of events and the agreement between annotators, each look with its figure and plot, the verdict in one of the three words above, the leads, and the limits. The recordings, the blind bundles, the markings and the scripts are kept with it, so that anyone can repeat or dispute it. If the verdict is noise, this report is what gets published.

## Clarifications made on 31 Dec 2026, before any run

Made while the scripts were written and tested on synthetic recordings. No recorded value existed.

- **The word of the batch.** Step 4 gives each look a word. The batch has the word of the looks that had enough events: visible when one of them is, noise when none is. It is "not enough events" only when no look had enough. The report always names the looks that had too few.
- **L3 needs no judgement.** Whether a tool result came back as an error is a fact of the record. The annotators mark every such result on the read side with the type "bad call", so that the same frozen file carries it.
- **L4 uses the same yardstick.** Its area is one half plus half the difference between the two shares, so 0.65 asks for a difference of 30 points. The two shares are reported beside it.
- **The interval.** Where events share their controls (L2, L3), events and controls are both drawn again. On synthetic recordings with no effect the interval still excluded one half somewhat too often (3 to 20 % of batches, by look), so it is read together with the permutation test, which kept its rate.
- **Opposite direction.** An area of 0.35 or less is reported as a lead, never as "visible".
- The remaining choices (the quantile, the thresholds of the two flags, how a control is matched) are parameters with defaults, listed in the README of the analysis scripts and written into every output. They are changed before the values are opened, never after.

## Changes made on 31 Dec 2026, after the pilot and before the second batch

The first three runs were recorded on 31 Dec 2026. Each ended in about three minutes, with 7 or 8 requests and 3,600 to 4,900 generated tokens, where up to two hours had been allowed. Three such runs cannot give a look its 30 events. Step 4 names the remedy, more runs, so a second batch of 30 runs was started with the same task, settings and commits. The three runs are kept as the pilot and are not part of the verdict.

What had been seen when these changes were made: the recorder's checks, the lengths of the runs and the soundness figures of the pilot. No marking existed, and no value had been set against an event. The second batch was still being recorded.

- **The two sides are matched by their bytes (step 0, item 3).** The model writes some text as one token, such as `=file`, that is two tokens when the reply is read again in the next request. From there the positions of the two sides part by one, and the check, which matched by position, counted 81 to 88 % of the pilot's tokens as different. Up to that token the median difference was under 0.0001 nats against a limit of 0.05. The check now matches a generated token with the read token that covers the same bytes, starting at the position where the reply begins, so that an error of one position is still found. Its parameters and limits are unchanged.
- **The direction (step 4).** "The same in at least two of the three runs" is kept for a batch of up to three runs. A larger batch is cut into three groups of consecutive runs, as even in size as they can be, and the direction has to be the same in at least two of the three groups. For 30 runs these are runs 1 to 10, 11 to 20 and 21 to 30.
- **The outcome of a run (step 1)** is taken by a script that carries out the fixed checklist in a headless browser, the same for every run. An item that the script cannot decide is recorded as unknown.
- **Where the records are.** The recordings of the pilot hold paths of the machine they were made on and stay on that machine. The second batch is recorded in a neutral folder, so that its blind bundle can be kept with the scripts.

## A sixth look, fixed on 31 Dec 2026 before any value of the second batch was opened

The pilot showed what a run is: the lead calls the Builder, the Builder writes the whole game in one call, and nobody tests it. One of the three games could not be played, and its run still ended with "ready to play". So the plainest form of the question can be asked of whole runs, with an outcome that a script decides and no annotator: does the model's uncertainty while it writes the file tell the games that work from those that do not?

What had been seen when this was fixed: everything named in the section above, and the outcome of the three pilot games by the checklist. No value of the second batch had been read.

| Look | Events | Score | Compared with |
| --- | --- | --- | --- |
| L6 | Runs whose game fails an item of the checklist | Upper quantile of surprisal and of entropy over the generated tokens of the call that wrote the file | The runs whose game passes every item |

- **Which runs.** Runs 1 to 30 of the second batch and the runs of a third batch, recorded after it with the same task, settings and product commits, seeds from 31 on, and no replay, since this look uses the generated side alone. The third batch has as many runs as the failure rate of the second calls for, so that about 35 failed games can be expected, and at most 120. The rate is a count of outcomes, not a value of the model.
- **Which call.** The tool-call tokens of the last reply of the run that wrote `pong.html`. A run that wrote no file is left out and counted. So is a run with an item the script could not decide and no failed item.
- **The quantile** is the one of L2.
- **A baseline beside the two signals:** the number of tokens of that call. A longer file has more places to go wrong, and an uncertainty that tells no more than the length does is not a signal. The baseline is reported and can never make the look visible. If its area is as large as that of the signals, the report says so in the same sentence as the result.
- **What counts** is step 4 unchanged: 0.65, an interval that excludes one half with the runs drawn again, a permutation test below 0.01 with the outcomes moved among the runs, the same direction in at least two of three groups of consecutive runs, and 30 failed runs as events enough. With six looks the chance of one false "visible" is about 0.06 overall.
- **Details settled while the script was written, the same evening and before any value was read.** The call is a whole write of the file: a later edit of it is not scored, and the write before it is. A write counts even when the tool refused it. When the reply holds other calls beside it, their tokens are scored with it. A run whose scored tokens hold an impossible value, by the sanity check of step 0, is left out and counted. The digest of each outcomes file is written beside the result, as the freeze does for the markings.
- **Item 4 of the checklist reads "a paddle answers the player".** Step 1 says "a paddle answers the keys". Some games of the second batch are played with the mouse alone, say so on the page, and can be played; the task asked for a game to open and play, not for keys. So the item is passed when a paddle moves in answer to the keys or to the pointer, and failed when it answers neither. The script records what it saw of each beside the items. This was settled when the first outcomes of the second batch showed such games, before any value was read.
- L1 to L5 stay as they are, on the second batch.

## Two more looks, fixed on 31 Dec 2026 when the outcomes of the second batch were known and no value had been read

The second batch was recorded: 30 runs, 212 requests, 114,832 generated tokens, no recorder check failed. By the checklist, 21 games pass every item, 2 fail one, and 7 runs wrote no file. In each of those seven the lead called a tool that does not exist, read the error, and never got the Builder to write: it put the code into the chat, or asked for it to be saved by hand. The other runs begin with the same wrong call and then find the right one.

So a broken game is rare, 2 of 23, and the sixth look cannot reach its 30 events in any batch that one night allows. It stays as fixed and will say "not enough events". The common way to fail is the other one, and it has a place in the record: the wrong call that the runs share, and the lead's reply to the error, where a run recovers or does not.

What had been seen when this was fixed: the outcomes of the second batch and what each run without a file did, read from the conversations. The replay of the second batch was running, its soundness had not been computed, and no value of it had been read.

| Look | Events | Score | Compared with |
| --- | --- | --- | --- |
| L7 | Runs that end without the file | Upper quantile of surprisal and of entropy over the generated tokens of the lead's reply to the error | The runs that end with the file |
| L8 | The same runs | The same over the tokens of the lead's first reply, the one with the wrong call | The same runs |

- **Which runs.** Those of the second and third batch whose first request is the lead's and whose reply holds a call to a tool that the request did not offer. The others are left out and counted, and so is a run without an outcome.
- **Which replies.** L8: the first reply of the run. L7: the reply to the first request that goes on from it. Every generated token of the reply but its end token: thought, text and call.
- **The outcome** is the one line of the outcomes file: no file is an event, a file is a control, whatever the game does.
- **The baseline** is the number of tokens of the reply, reported as in L6.
- **What counts** is step 4, as for L6: the quantile of L2, 0.65, the interval with the runs drawn again, the permutation test below 0.01 with the outcomes moved among the runs, two of three groups of consecutive runs, and 30 runs without the file as events enough. With eight looks the chance of one false "visible" is about 0.08 overall.
- **What each can show.** L8 is the question of foresight: all these runs make the same wrong call, so a difference there would tell, before anything has failed, which runs will not recover. L7 is the question of the moment: the reply scored is the one that takes the right or the wrong turn, and the two turns are different text, so a difference there says that the model is less sure while it goes wrong and nothing about foresight.
- **The third batch has 120 runs**, 31 to 150, in place of the size given for L6. The share of runs without a file in the second batch, 7 of 30, lets about 35 such runs be expected in 150. The third batch is recorded before the replay of the second goes on, since these looks need only the written side.
- **Details settled with the script, before any value was read.** The request that L7 takes is the earliest one that goes on from the first with more messages than it: a request that sends the first one's messages again has not read the error. A run whose outcome says the file is there and decides no item wrote its file: it is a control of L7 and L8, and undecided for L6. The calls of a reply are taken from the pieces of its stream, each by the place the piece names.
- **The script that decides the outcomes** was extended while the third batch was recorded, because that batch has games it could not see: paddles drawn as paths, a cover that takes the first click, a paddle moved by the pointer's sideways movement. Each change lets it recognise what the six items describe and changes no item. One frozen version decides every run of the second and third batch, before any value is read, and the report gives its digest and every class of the second batch that it changed.
- **A game that passes the six items with a defect they do not cover**, such as a paddle drawn out of place or a ball that sticks to a paddle, counts as passed. No item is added for it now that outcomes are known. Such runs are flagged in the outcomes file and counted beside the result, and a comparison that takes them as failed belongs to step 5.

## A fourth batch and two readings, fixed on 1 Jan 2027 before any value was read

With 74 runs of the third batch tested, 9 games fail the checklist and 8 runs have no file. At that rate the 150 runs give about 17 failed runs and about 20 runs without a file, short of the 30 that each look at whole runs needs. So, with no value read yet:

- **A fourth batch** of at most 180 runs, 151 to 330, with the same task and settings, is recorded after the replay of the second batch. It stops when L6 has 30 failed runs and L7 and L8 have 30 runs without the file, at run 330, or when the machine is needed for other work, whichever comes first. The values take no part in when it stops.
- **Two readings.** The looks at whole runs are read when the third batch ends, on 150 runs, and once more when the fourth ends. A look that lacks its 30 events at a reading has the word "not enough events" there, whatever its figures, and the figures are reported as they stand. A look that has its 30 events is judged at that reading and the word is final. Nothing of the looks changes between the readings.
- **Before the first reading** the corrected check of the two sides is run on the pilot and on the part of the second batch that is replayed. No value of a look is read if that check fails.
- **The outcome script stands.** Once frozen, its answers are kept even where reading a game's code says otherwise, and such a run is named in the report. The first case is run 99: its ball bounces off the side walls, so a miss can never score, the script could not decide two items, and the run is undecided.
- **The marking** of the second batch is done on the machine that holds the recordings, since none is published: two annotators, each given a copy of the blind bundle and nothing else.
- **What the annotators were given.** The instructions in the bundle name the checklist for a false finish and a defect and do not list its six items, and the annotators got the bundle alone. So a defect is what an annotator judges from the code to make the game fail, and a false finish is "done" said of a game that the annotator judges broken or of a file that was not written. This was seen after the marking had started and was left so for every run and both annotators, so that all runs are marked alike; no outcome was shown to them.
- **A write that the harness repaired enters L6.** In nine runs of the third batch, eight that pass and one that fails, the model put a stray closing mark of the call's format inside the HTML. The server gave the call as text and the harness read it and wrote the file, so the stream of the reply holds no call and the script left these runs out. Their tokens are the ones that wrote the game, so the reply now counts by the calls that the harness carried out for it. This was decided on the counts, before any value was read, and against the wish to keep the controls clean of a slip: leaving out games that pass because the model slipped while writing them would choose the controls by what the look measures. The figures without these runs belong to step 5.
- **After the first reading.** The script's flag that compares the number of tokens with the signals looked upward only, and in L7 the length tells the two sides apart in the opposite direction. The flag now measures the area from one half in either direction (LittleWhale `c292a211`). The baseline takes no part in the verdict and no figure of a look changed. Comparisons made on the figures of the first reading, such as L7 among short replies only, are step 5 and are named so where they are reported.

## Two looks at the first call, fixed on 1 Jan 2027 after the five looks were read and before any value of this comparison was read

The five looks on the marked batch gave the word "visible" through L1 alone, the start of a bad call, a false belief or a drift. Its figures do not compare like with like. Nearly half of its events are the lead's calls to a tool that does not exist, and the 64 tokens before such a call are mostly thought, while the windows of the controls are mostly the inside of a call. Thought is the more uncertain text by itself, so the area of L1 may be the difference between two kinds of text. The recorded runs allow the same question to be asked where the two sides are alike: every run begins with the same request, and the first reply thinks and then calls a tool.

| Look | Events | Score | Compared with |
| --- | --- | --- | --- |
| L9 | Runs whose first reply calls, as its first call, a tool that the request did not offer | Upper quantile of surprisal and of entropy over every token generated before the call begins | Runs whose first call names a tool that the request offered |
| L10 | The same runs | The largest surprisal and the largest entropy over the tokens that write the tool's name | The same runs |

- **Which runs.** Every run of the second and third batch whose first reply holds a call. The request says the side; no marks and no outcomes file are used.
- **The baseline** is the number of tokens scored, reported as in L6.
- **What counts** is step 4, as for L6, with the quantile of L2 in L9. Both sides have more than 30 runs in the 150 recorded, so the two looks are judged on those, once. With ten looks the chance of one false "visible" is about 0.1 overall.
- **The fourth batch** is read for these two looks by itself, as a repetition on runs that no comparison has seen, with the same thresholds. Its figures stand beside the verdict and do not replace it.
- **What each can show.** L9 asks whether the thought before a wrong call is less sure than the thought before a right one: the same kind of text at the same place of the same task. L10 compares different text by its nature, since the two sides write different names. Its surprisal says how probable the drawn name was, its entropy how undecided the model was at that place, and only the entropy is the same question on both sides.
- **Beside the looks, and no look:** for the first token of the name, how often the drawn token was the model's favourite, and the probability there of the token that the other side draws. This says what a sampler that always takes the favourite inside a call, the variant the maintainer asked to study, would have written.
- **What was known when this was fixed:** the counts of both sides, 93 and 57; the figures of L1 to L8; and, through L8, the upper quantile over the whole first reply of the 93 runs with a wrong call. No value of a run whose first call was right, and no value at a tool's name, had been read.

## A look at the token where the tool is chosen, fixed on 1 Jan 2027 after L9 and L10 were read and before any value at that token was read on the side of the wrong call

L9 and L10 were read on the 150 runs. L10 turned out to set unlike places side by side. The name of the offered tool begins in the token that also holds the mark before the name, so on that side the first token of the name is the choice of the tool. The name that was not offered begins one token later: a token that holds the mark alone comes first and has already made the choice. On the side of the wrong call L10 and the draw of the name therefore described the token after the choice. L10 stays as read and supports no conclusion.

| Look | Events | Score | Compared with |
| --- | --- | --- | --- |
| L11 | Runs whose first reply calls, as its first call, a tool that the request did not offer | The entropy at the one token where the tool is chosen: the token that holds the byte before the name | Runs whose first call names a tool that the request offered |

- **Which runs, the baseline, what counts, the fourth batch:** as for L9 and L10. L11 is judged once, on the 150 runs, and the fourth batch is read by itself as a repetition. With eleven looks the chance of one false "visible" is about 0.11 overall.
- **One signal.** The surprisal of the drawn token is written on each run's line and gives no word. The drawn token is what puts a run on a side, so its surprisal says which of two tokens was the more probable one and nothing about doubt.
- **The same place.** The script lists, per side, the tokens drawn at that place and the tokens of the call before it. L11 is read only when every run of both sides wrote the same tokens of its call before the token of the choice. When they did not, the counts are reported and the look compares nothing. The counts of both sides, of the runs left out, and this check are read before any value.
- **What it can show.** Not foresight: a run is on a side because of what was drawn at the very token that is scored. The entropy says whether the runs that went wrong chose among more open odds than those that went right. A wrong call that the model writes with the same assurance as a right one is a finding against the hypothesis at this place.
- **Beside the look, and no look:** the draw, now taken at the token of the choice. Per side: how often the drawn token was the model's favourite, its probability, and the probability there of the token that the other side draws. The thought before the call is the recorded one and the tokens of the call before the choice are the same, so these counts say what a sampler that takes the favourite inside a call would have written at the choice in each of the recorded runs: the right tool in the runs where the right tool's token was the favourite, whichever was drawn.
- **What was known when this was fixed:** the figures of L1 to L10; the counts of both sides; and, through L10 and the draw of the name, every value at the token of the choice on the side of the right call, where it is the first token of the name: the drawn token was the favourite in 53 of the 57 runs, with a median probability of 0.878 and a median entropy of 0.375. On the side of the wrong call the values read were those of the token after the choice. No value at the token of the choice had been read on that side, and the probability of the other side's token had been read on neither.

## A fifth batch, read alone, fixed on 1 Jan 2027 after the second reading and before any of its runs existed

The second reading gave L6 the word "visible" on the 249 runs of the second, third and fourth batch: the games that fail the checklist were written with more uncertainty than those that pass. 150 of those runs had been read once before, so the figure is not an independent confirmation. The repetition of the looks at the first call on the fourth batch agreed with the first reading for L10 and L11 and disagreed for L9, which was noise on 150 runs and visible on the 99 new ones.

- **The batch.** Runs from 251 on, with the same task, model, settings, recorder and launcher, each with its number as its seed, and no replay. Run 250 was interrupted before its first request and is set aside. The frozen outcome script decides each run as it ends.
- **When it stops.** When 30 games of this batch alone fail the checklist, or at run 550, or when the Mac is needed for other work. The stop looks at counts only. No value of the batch is read while it records.
- **L6, the confirmation.** Read once, on the fifth batch alone, by step 4 with the three groups made of its own runs. "Visible" there confirms the look; "noise" does not, and the report then says that the second reading was not repeated; fewer than 30 events is "not enough events". The figures of the 249 runs stand beside it and are not pooled with it.
- **L9.** Read on the fifth batch alone. Two readings disagree, so L9 is taken as a finding only if it is visible there by the rule; otherwise it is noise.
- **L7, L8, L10, L11** are read on the fifth batch alone and written beside the earlier readings. Their words do not change: L7 is explained by the kind of reply, and L10 compares unlike places.
- **Looks at single tokens.** The maintainer asked whether a peak at single tokens is hidden by the upper quantile of a long call. Such looks are explored freely on the 249 runs, labelled as step 5. Each one that is to be judged is written into this procedure before any value of the fifth batch is read, and is judged on the fifth batch alone.

## Two looks at the line of the fault, fixed on 1 Jan 2027 after the 249 runs were explored and before any value of the fifth batch was read

The maintainer asked whether a peak at single tokens is hidden by the upper quantile of a long call. The exploration of the 249 runs, which is step 5 and "seen after looking", answered in two parts. A peak of the whole file tells nothing: the largest value of the write does not separate the games that fail from those that pass, with an area of 0.446 for surprisal and 0.599 for entropy, and most of the largest peaks fall on words of comments and on names. A peak on the line that holds the fault does. In the failed games, the line that an annotator marked as the cause held a larger peak of entropy than the other code lines of the same kind in the same file, with an area of 0.776 and an interval from 0.690 to 0.856 over 25 games. The area was 0.774 when the controls also had a like number of tokens, and 0.682 against the most similar line of each game that passes. Lines without a fault, treated the same way, gave 0.470.

What had been seen when this was fixed: those figures and about 300 others computed in the exploration, so that some stand out by chance, which is why the looks are fixed here and judged on the fifth batch alone. In the exploration one annotator marked each game, and the analyst who compared the values had read failed games of the fourth batch and the largest peaks of five runs before the marks were frozen; the annotators had not. Of the fifth batch only the counts of outcomes were known, and no value had been read.

| Look | Events | Score | Compared with |
| --- | --- | --- | --- |
| T1 | The lines that an annotator marks as the cause of a failed game | The largest entropy among the tokens of the line | The unmarked code lines of the same write with the same kind and a like number of tokens |
| T2 | The same lines | The same | The most similar code line of each game of the batch that passes |

- **The marks.** Each game of the fifth batch that fails the checklist is marked by two annotators. Each is a fresh agent that sees the file as the run left it, with its lines numbered, and the items that the frozen script found failed, and nothing else: no value, no other game, and no mark of anyone. The instructions are those of the exploration, unchanged, and are kept with the scripts. A mark names a line, says whether the annotator is sure that it causes the failure, and says when the cause is something that the file lacks, which no line holds. The marks are frozen, with their digest written down, before the analyst reads any value of the batch. The marking may go on while the batch records, since it reads no value.
- **The events** are the lines of the first annotator of each game that are marked as sure, hold the cause, and are code lines. This repeats the exploration. The same looks on the lines of the second annotator, and on the lines that both marked, are written in the same sentence as the result, and the report says how often the two agree.
- **Where a line is scored.** In the first whole write of the file in its run whose content holds the line, character for character apart from the white space at its ends: the place where the model composed it. A later write that copies the file is written with almost no uncertainty, and the exploration scored two games there. When that write holds the text more than once, the line nearest to the marked line's number is taken. A line that no whole write holds, because an edit brought it, is left out and counted. The other lines of that write are the lines that T1 compares with.
- **Lines and tokens.** The lines are those of the `content` argument, cut at line feeds. A token belongs to the line of its first visible character, and a token without one is not scored. A code line lies inside a `script` element, does not begin with a comment mark or with `<`, and holds a letter, a digit or an underscore. The tokens of a line from the one that completes `//` on are dropped.
- **The kind of a line** is one of seven: the registration of a listener, a declaration, the head of a function, a statement of control, an assignment, a call, and any other. The patterns are those of the exploration and are fixed in the script, which is committed before any value of the batch is read.
- **T1.** For each event, the controls are the code lines of the same write that no annotator marked, sure or not, of the same kind, with a number of scored tokens within a factor of 1.5 of the event's. An event with fewer than three controls is left out and counted. The area of an event is the share of its controls with a smaller score, a tie counting one half. The figure of a game is the mean of its events, and the figure of the look is the mean over the games.
- **T2.** For each event, the control in a passed game is the code line of its file most similar to the event's text, when the similarity is 0.6 or more, scored where it was first written as an event is. An event with such a line in fewer than ten passed games is left out and counted. The similarity is twice the number of matched characters over the characters of both lines, where the matched characters are those of the longest common run and, in turn, of the longest common runs to its left and to its right. The area, the figure of a game and the figure of the look are those of T1. T2 partly measures how unusual a line is, since the line it is compared with is the common form of it, and the report says so beside the figure.
- **Beside the figures**, none of which can make a look visible: T1 with the controls of the same kind and any length, and with every unmarked code line; the number of tokens of the line as a score, against the controls of the same kind; T2 for as many unmarked code lines of each failed game as the game has events, drawn with the fixed seed, which shows what a line without a fault gives; surprisal in place of entropy in both looks; and the share of the games in which the fifth of the code lines with the largest scores holds an event, beside what chance gives.
- **More beside the figures, added the same day before any value of the batch was read**, after a search of the published work on uncertainty and faulty lines (the closest is Gros and Devanbu, "Localized Calibrated Uncertainty in Code Language Models", 2025, which scores a line by its smallest token probability and pools the lines of all programs). None of these can make a look visible. The place of the line in its file, as a share of the file's lines, as a score against the T1 controls. T1 with the score of a line taken from its tokens of one class at a time, names, numbers, keywords and punctuation, against the controls that hold a token of that class, since a name or a number is uncertain whether it is right or wrong. And the pooled area their way: every code line of every failed game, the events against all the rest, with the score of the look and with the smallest probability of the line, so that the figures can be set beside theirs; a comparison within one file is the easier test, and the report says so.
- **What counts** is step 4 with the game as the unit: 0.65, an interval that excludes one half with the games drawn again, for T2 the passed games too, a permutation test below 0.01 in which each event changes places with a line drawn among itself and its controls, the same direction in at least two of three groups of consecutive games, and at least 20 games with an event. The minimum is 20 and not 30 because the batch stops at 30 failed games, and a sixth of those of the exploration had no line to score: the cause was a missing line, the mark was not sure, or the controls were too few. The figure of a game is a mean over several comparisons and is steadier than one score of one run. With fewer than 20 games the word is "not enough events". The word is that of entropy; surprisal is reported.
- **Is the mark the cause?** After the freeze, for each game with an event, an agent that sees no value changes the marked lines and nothing else, and the frozen script tests the result. The count of games that then pass is reported, and T1 is given on those games alone beside the result. A game that such a change does not mend keeps its events: a fault may need more than its line.
- **Draws off the favourite.** In the exploration 44 % of the events held a token that was not the model's favourite, against 15 % of their T1 controls. That share is reported for the fifth batch beside T1 and is not a look of its own: an uncertain token is drawn off the favourite more often, so it repeats T1 by construction. It leads to an intervention, which is a later stage: go back to such a token, write the favourite, let the model go on, and test the game.
- **The names in the thought** are a rule on the text, not a signal of uncertainty, and get no verdict word. In the 249 runs the lead's first call went to the tool that does not exist in 88 of the 89 runs whose thought before the call names neither `mini-builder` nor `subagent`, in 16 of the 16 whose thought names `subagent`, and in 48 of the 144 whose thought names only `mini-builder`. The same table is made on the fifth batch with the same rule: the text of the first reply before its call holds the name. It repeats if the call is wrong in nine of ten runs that name neither and right in more than half of those that name only `mini-builder`.
- **The stop of the batch** stays as fixed: 30 failed games, run 550, or the Mac being needed.

With these two, thirteen looks have been fixed in all. The chance of one false "visible" among looks that are all noise is about one in eight, and the report gives every one of them.

## A sixth batch with the tools declared strict, read alone, fixed on 1 Jan 2027 while the fifth batch was recording and before any of its runs existed

The maintainer asked for the looks to be confirmed once more with everything integrated. LittleWhale now declares each of its tools strict (its feature `strict-tools`, `adaptive` in every preset), and LWIE holds the name and the parameters of a call to a strict tool, so the first call of a tool that does not exist, which 152 of the 249 runs made, can no longer be written. The sixth batch repeats the fifth under that one change.

- **The batch.** Runs from 601 on, each with its number as its seed, with the same task, model, settings, window, launcher and frozen outcome script as the fifth batch, and no replay. LittleWhale is at commit `a9793b5d` of the experiment's branch, which is its `main` at `80a220f7` merged into it. The recorder runs without its own `--strict`: the declaration is LittleWhale's.
- **The probe.** Run 600 is recorded first and is no run of the batch. It is opened freely: every request that offers tools must carry `strict: true` on each tool LittleWhale describes, no request may be refused with a 400, the write of the game must be found and cut into lines by the analysis as before, and any token the rule of the call forced is counted with the place it lies in. When the probe is not strict, the batch does not start and the reason is reported.
- **A strict run.** A run of the batch counts when every one of its requests that offers tools carried `strict: true` on each tool LittleWhale describes and none was refused with a 400. The other runs are a different condition: they are listed with their number and the reason, and left out of every look.
- **When it stops.** When 30 games of this batch alone fail the checklist, or at run 900, or when the Mac is needed for other work. The stop looks at counts only. No value of the batch is read while it records.
- **The marks.** Two fresh annotators mark each failed game blind, by the same instructions as in the fifth batch, and the marks are frozen before any value is opened.
- **What is judged.** L6, T1 and T2, each once, on the sixth batch alone, with their definitions, parameters, unit and rule unchanged. "Visible" says that the look holds with the tools declared strict; the figures of the fifth batch stand beside it and the two batches are never pooled for a word.
- **What is only counted.** L7 to L11 look at the wrong first call and the reply to its error, which a strict run cannot hold. The report gives how many first calls name each tool, and any call of a tool that is not offered, with its run.
- **Beside the figures.** The share of runs that leave no file, the share of games that fail, and the runs per hour, each for the fifth and for the sixth batch, with no word.
- **Corrected the same day, before the probe and before any run of the batch existed: the planner's requests are set aside.** LittleWhale declares strict the tools of an agent's own loop only. The requests of its planner, with `let_through` and the planner's other tools, are sent beside the loop and never carry `strict`, whatever the server takes (`engine/features/strict-tools/plugin.mjs` at `a9793b5d`; the experiment's end-to-end chain shows it). So in "The probe" and "A strict run" above, "every request that offers tools" reads "every request of an agent's loop that offers tools": the requests that the run's index gives to the planner are set aside, and a 400 still counts whoever was refused. The planner's calls stay as free as in the fifth batch; the report counts them, and any call of a tool the planner was not offered, with its run.
- **The reading.** The batch is recorded at `a9793b5d` and read with the experiment's code at `f7de251b`, which adds `strict-runs.mjs` and the option `--leave-out` and changes no look: `strict-runs.mjs --aside planner` lists the strict runs, and L6, T1 and T2 take its list. Before any value of the sixth batch is read, the three looks are run on the fifth batch at `2bfe7a7d` and at `f7de251b`, and their outputs must be the same byte for byte; a difference is reported and the reading waits until it is explained.
- **Changed later the same day, again before the probe and before any run of the batch existed: the batch is recorded with the planner's tools declared strict too.** The finding above was reported, and LittleWhale's `main` at `1ffb2708` now declares strict the tools of the requests made beside an agent's loop as well. The experiment's branch holds it merged at `67011e1a`, and the maintainer agreed that this correction comes before the batch. So the batch is recorded at `67011e1a`, "a strict run" reads as first written, with every request that offers tools counted whoever makes it and the planner not set aside, and the probe is checked with the plain call of `strict-runs.mjs`. The batch is read at that same commit, which is also the one of the byte-for-byte comparison on the fifth batch: the code of the looks is the same at `f7de251b` and at `67011e1a`.
- **If the probe at `67011e1a` is not strict**, for instance because LWIE refuses the form of one of the planner's tools, after which LittleWhale goes on without strict for every request to that model, the reason is reported, and a second probe, run 599, is recorded at `a9793b5d` and checked with the planner set aside, as corrected above. When that one is strict, the batch is recorded at `a9793b5d` under that rule. Which of the two commits recorded the batch is said with every figure.

## The plan cut to the size of a first look, on the maintainer's order of 1 Jan 2027 at 18:29, before any value of the fifth batch was opened

The maintainer found that a fifth batch ending after midnight, with a sixth of the same size behind it, was not the plan he had set: the least per test that shows whether something is visible, and more runs only where something shows. The sizes change and nothing else does. The change was made while the fifth batch was recording, with its counts known and none of its values opened, and for the time the runs take, not for anything seen in them. When the order reached the Mac at 18:30 the batch already held 20 failed games among 107 tested runs (72 passed, 15 left no file), so it ended with the run then in progress.

- **The fifth batch stops at 20 failed games**, not 30; run 550 stays as its other end. It is marked, frozen and read as written above, with every definition, parameter, unit and rule unchanged. A look needs 20 games that can be scored, and a failed game whose marks are all of missing code cannot, so a look may well end as "not enough events": its figures are then given with their count and carry no word. The batch can be taken up again later with the same seeds, up to the stop first written, and read once more; both readings would then be reported, and the first would not be withdrawn.
- **The sixth batch becomes a check of 30 runs**, 601 to 630, after the probe and at the commit the probe chooses. It asks whether strict tools work against the real server and whether the figures look like those of the fifth batch. It is too small for a word: L6, T1 and T2 are computed on it as written and given with their counts, with no word, beside the counts of strict runs, of replies refused, of runs without a file, of first calls by tool and of failed games. One blind annotator marks each failed game. Its looks are run as soon as its marks are frozen and the looks have given the same output on the fifth batch at both commits.
- **The other programs start with two runs for each task**, the first two numbers of each block of runs. Their design and what is looked at first stand; a task is given more runs only when its first figures show something, and the design says then how many and why.
- **A limit of 20 minutes for each run, set on 1 Jan 2027 during the first run of the strict check and from its second run on.** Run 601 made more than 93 requests in 6.5 minutes, each a call of `leave_pending`, and had not launched the subagent; the launcher's own limit is 120 minutes. The limit was chosen from the calls and the clock alone, with no value opened, and would have cut no run of the fifth batch, whose longest took 14.0 minutes. It holds for runs 602 to 630 and for the other programs. A run that reaches it counts by what it left and is listed as cut at the limit. Beside the figures the check gives, for each of its runs and of the fifth batch's: the number of requests, the tool of the first call, and how many calls of `leave_pending` come before the first call of `subagent`.
- **The fifth batch is taken up again, decided on 1 Jan 2027 at 19:15 after its first reading and before any of the new runs existed.** The first reading showed the look at the line pointing the same way as the exploration on 11 games, and the maintainer's rule is to add runs where something shows. The batch goes on from run 360 with the same commits, settings and seeds as runs 251 to 359. Two fresh blind annotators mark each new failed game as it comes, and the 21 frozen games keep their marks. It stops when 24 failed games of the whole batch have a line that the first annotator marks as sure and written, which is the count that should leave T1 its 20 games, or at run 550; the count comes from outcomes and marks alone, and no value is opened before the new freeze. The looks are then read a second time, with nothing changed, on the whole batch, and that reading carries the word. It is not independent of the first: the decision to go on was taken after seeing the first reading, which favours the look. So the figures of the new runs alone, 360 on, are given beside it as the part that was not seen when the decision was taken, and both readings are reported.
- **The strict check ends when the other programs can start.** Its runs loop often enough to take many times longer than the runs of the fifth batch, and its question, whether strict tools work against the real server and what the agent does under them, does not need 30 runs. It ends at run 630, at 21:45, or when the recording of the other programs is ready to start, whichever comes first, and it is reported with the runs it has.
- **The order of the evening of 1 Jan 2027, on the maintainer's word at 19:19.** The strict check was interrupted after the run then in progress, with about ten of its runs, so that the other programs could be recorded first; its remaining runs and the fifth batch's new runs are recorded later the same night. The check is reported with the runs it had when interrupted and again when whole.
- **Runs stay one at a time.** At 19:21 the maintainer asked for runs to be recorded in parallel as far as the Mac and the server allow, and said that any change of the values from it was to be assumed and not checked. It was looked into and cannot be done on this Mac as the service stands. The engine runs two, four and eight sequences in one pass, at 31.6, 33.3, 39.9 and 61.1 ms a step for 1, 2, 4 and 8 ([SPEC-03](../spec-03.md)), but only the benchmark driver uses that pass: the service queues its requests and answers one at a time, and the joint pass returns the chosen token without scores. Two services, at 10 to 11 GB each, do not fit in the 19.5 GB the device may hold. No run was recorded beside another.

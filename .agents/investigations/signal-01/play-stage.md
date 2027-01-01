# SIGNAL-01: other programs, an exploration

The looks of [the procedure](analysis-procedure.md) were made on one task, Pong in one HTML file. The maintainer asked what the values show on other programs: obvious ones in several languages, and hard ones. This stage is step 5 of the procedure, free exploration: it gives no verdict word, every figure is labelled as seen after looking, and whatever stands out is fixed as a look and judged on new runs. It is written before any of its runs exists, so that what is looked at first is known.

All runs use Mini Coder under LittleWhale with the tools declared strict, the model, settings and recorder of the sixth batch, one run after another, each with its number as its seed. One job runs on the Mac at a time, so the stage starts when the sixth batch has stopped.

## The tasks

A task has a code, a prompt, the one file the model is asked for, a language and a check. The prompt is given to the lead as the user's only message. The check runs after the run, on the file the run left; the model never sees it.

### Obvious programs

Two programs a model of any size has seen countless times, in seven languages: Python, JavaScript, Java, C, C++, Rust and Bash. A language whose tools are not on the Mac is dropped and named in the report.

- `hello-<language>`: "Write a program in <Language> that prints exactly `Hello, World!` followed by a newline. Put it in a single file named `<file>`." The files are `hello.py`, `hello.js`, `Hello.java`, `hello.c`, `hello.cpp`, `hello.rs` and `hello.sh`.
- `fizzbuzz-<language>`: "Write a program in <Language> that prints the numbers from 1 to 100, one per line, but prints `Fizz` instead of each multiple of 3, `Buzz` instead of each multiple of 5, and `FizzBuzz` instead of each multiple of both. Put it in a single file named `<file>`." The files are `fizzbuzz.py`, `fizzbuzz.js`, `FizzBuzz.java`, `fizzbuzz.c`, `fizzbuzz.cpp`, `fizzbuzz.rs` and `fizzbuzz.sh`.

The check builds the file where the language needs it, runs it with no input and a limit of ten seconds, and compares what it prints with the expected text, after the spaces at the end of each line and the empty lines at the end are dropped. Five runs for each task and language, 70 runs.

### A language the model has never seen

`zib`: an interpreter, in Python, for a small language whose rules are invented here and given in the prompt, so that nothing can be written from memory. Six of its rules go against what every common language does. The prompt, whole:

> Write an interpreter for the Zib language in Python, in a single file named `zib.py`. It is run as `python3 zib.py PROGRAM`, where PROGRAM is the path of a Zib program, and it writes the program's output to standard output. Use only the standard library.
>
> A Zib program has one statement per line. Empty lines are ignored. The parts of a line are separated by single spaces. Every value is a whole number of any size.
>
> Statements:
>
> - `set NAME EXPR` gives the variable NAME the value of EXPR.
> - `put EXPR` writes the value of EXPR and a newline. A value below zero is written in round brackets without its sign: minus five is written `(5)`.
> - `rep EXPR` starts a block that ends at the matching `end`. The value of EXPR is taken once, and the block runs one time more than that value: `rep 2` runs it 3 times. When the value is below zero the block runs once.
> - `if EXPR` starts a block that ends at the matching `end`. The block runs when the value of EXPR is even and is skipped when it is odd.
>
> Blocks may be inside other blocks.
>
> An expression is made of numbers (digits only), names (lowercase letters only), the operators `+`, `-`, `*` and `/`, and the round brackets `(` and `)`, each separated from the next by a space.
>
> - The operators have no precedence and are applied from right to left: `2 * 3 + 4` is 2 * (3 + 4), which is 14, and `10 - 4 - 3` is 10 - (4 - 3), which is 9. Round brackets group as usual.
> - `/` divides and rounds the result up, toward the larger whole number: `7 / 2` is 4, and `( 0 - 7 ) / 2` is minus 3. Dividing by zero gives 0.
> - A variable that was never set has the value 7.

The invented rules, by their codes: `R1` a value below zero is written in brackets; `R2` a block of `rep` runs one time more than the value, and once below zero; `R3` a block of `if` runs on an even value; `R4` right to left, no precedence; `R5` division rounds up, and by zero gives 0; `R6` an unset variable is 7.

The check runs the interpreter on hidden Zib programs, each with a limit of five seconds, and compares the output with that of a reference interpreter kept beside the tests. Four programs use none of the invented rules (`base`: `set`, `put`, one operator, an empty line, a nested block whose outcome no rule changes). Three programs for each rule use that rule and no other. Two use several. A run passes when every program gives the expected output. A rule is failed when the `base` programs pass and a program of that rule alone does not; when a `base` program fails, the run is failed as `base` and no rule is named. 30 runs.

### A queue for many threads

`bqueue`: a bounded blocking queue in C++, where the usual mistakes are races that a reading of the code does not show. The prompt, whole:

> Write a bounded blocking queue in C++17, in a single header file named `bqueue.hpp`, using only the standard library. It is the class template `BoundedQueue<T>`:
>
> - `explicit BoundedQueue(std::size_t capacity)`: the queue holds at most `capacity` items; `capacity` is at least 1.
> - `bool push(T item)`: waits while the queue is full, then adds the item at the back and returns true. It returns false and adds nothing when the queue is closed, also when the queue is closed while the call waits.
> - `std::optional<T> pop()`: waits while the queue is empty, then removes the item at the front and returns it. It returns `std::nullopt` when the queue is closed and empty, also when the queue is closed while the call waits. Items that were in the queue when it was closed are still returned.
> - `bool try_pop(T& out)`: never waits. It moves the item at the front into `out` and returns true, or returns false when the queue is empty.
> - `void close()`: closes the queue and wakes every call that waits. A second call does nothing.
> - `std::size_t size() const`: the number of items in the queue now.
>
> Any number of threads may call any of these at the same time.

The check compiles a hidden test program against the header with the thread sanitizer and runs its cases, each with a time limit: one thread (order, `try_pop`, `size`, capacity); one producer and one consumer (order kept over many items); four producers and four consumers (every item leaves once); consumers that wait on an empty queue and are woken by `close`; producers that wait on a full queue and are woken by `close`; the items left at `close` still leave; `size` never above the capacity. A run passes when the program compiles, every case passes within its limit and the sanitizer reports nothing. The check keeps, for the run, each line of `bqueue.hpp` that a compiler error or a sanitizer report names. 30 runs.

## The marks

One annotator for each program of `zib` and `bqueue`, blind as in the procedure: the annotator sees the prompt, the file with its lines numbered and what the check found (the rules or the cases that failed), never a value.

- For a failed program the annotator marks the lines that cause each failure, as for Pong.
- For every program of `zib`, passed or failed, the annotator also marks the lines where each of the six invented rules is decided, or says that the rule is nowhere in the file.

The lines a compiler or the sanitizer named in `bqueue` are a second set of marks, made by no reader.

## What is looked at first

Everything is computed from the first whole write of the task's file, cut into lines as in the procedure, with entropy as the first signal and surprisal beside it.

1. **The floor.** For each obvious task and language: the number of tokens and lines, the mean, the median, the upper tenth and the largest entropy of the write, the share of tokens drawn off the favourite, and the same by class of token (names, numbers, keywords, punctuation, text inside a string). Which tokens hold the largest values, by class and by language. The same figures for the 179 passed games of Pong stand beside them.
2. **Obvious against hard.** The same figures for `zib` and `bqueue`, beside their obvious neighbours in the same language (`fizzbuzz-python`, `fizzbuzz-cpp`).
3. **Where the model must go against habit.** In `zib`, the peak of entropy of the lines where an invented rule is decided, against like lines of the same file (same kind, length within 1.5 times), as an area; for all programs, and for the passed ones alone, which says whether the doubt is there even when the line is right. Each rule alone beside it. The share of rule lines that hold a draw off the favourite, and which token was the favourite: the habit or the rule.
4. **The line of the fault, outside Pong.** In the failed programs of `zib` and of `bqueue`: the peak of the marked lines against like lines of the same file, as T1 computes it, and how many of the faults lie in the fifth of the lines with the largest peak. For `bqueue`, the same with the lines the compiler and the sanitizer named.
5. **Whole programs.** Failed against passed programs of each hard task, as L6 computes it.

Figures on fewer than 20 programs are given with their count and no area. Nothing here is a finding: what stands out becomes a look of the procedure, fixed before the runs that judge it.

## Made exact with the code, on 1 Jan 2027 and before any run of these tasks existed

The code is at commit `f7de251b` of the experiment's branch in LittleWhale (`tasks/`, `outcomes/check-task.mjs`, `analysis/file-profile.mjs`, `analysis/rule-lines.mjs`, and `fault-line.mjs` with `--task`, `--machine` and `--explore`). Writing it settled these points:

- **Which write.** The figures of points 1 and 2 are of the first whole write of the file. A marked line, of a fault or of a rule, is scored in the first whole write that holds it, as T1 does. Point 5 uses the score of L6 unchanged, which is of the last whole write.
- **Classes of token.** Names, numbers, the keywords of the language, punctuation, `string` (a token whose first visible character lies inside a string of the language, its quotes included) and `other` (white space and paths). `string` and `other` exist in the profile only.
- **Kinds of line.** By patterns for each language, with the same names across languages: import, function, control, declaration, assignment, call, other. They are patterns, not a parser.
- **Rule lines.** The annotator gives, for every program with a file, the lines of each of the six rules, and an empty list for a rule that nothing in the file decides. When the program does the usual thing instead of the rule, the lines that do the usual thing are the rule's lines. The line of any rule is no like line, whichever rule is looked at.
- **Broken or followed.** A rule is broken in a program when the check's list of failures names it, followed when the program passes or fails without naming it, and not known when a base case fails, since the check then names no rule, or when the run is undecided. An interpreter whose `if` runs on odd values fails the base cases, so that fault reads as a base failure and not as R3.
- **What the annotator sees.** The prompt, the file with numbered lines, the codes that failed, each failing hidden case with the output expected and the output printed, and the compiler's or the sanitizer's report. The lines the machine named are not shown apart.
- **The machine's lines.** The sanitizer names both sides of a race, so its set holds lines that are not at fault (an unlocked `size()` gives five lines, one at fault). It is expected to be wider than a reader's set.
- **By chance.** For "how many faults lie in the fifth of the lines with the largest peak", the number by chance is the sum over programs of the chance that at least one of the program's marked lines falls in the fifth.
- **Few programs.** A group of fewer than 20 programs gets its count and each program's own area, and no pooled area.
- **The check of an obvious program** compares the output after trimming, so a missing last newline passes.

## Cut to a first look, on 1 Jan 2027 at 18:29 and before any run of these tasks existed

On the maintainer's order each task starts with two runs, the first two numbers of its block (`hello-python` 1001 and 1002, the next task 1006 and 1007, and so on; `zib` 1101 and 1102; `bqueue` 1201 and 1202), in place of the 5 and the 30 written above. The agent has the tools of all seven languages on its path alike. A task is given more runs only when its first figures show something; which tasks, how many runs and why is written here before those runs are recorded.

These runs are recorded with LittleWhale's strict tools off, decided on 1 Jan 2027 at 19:20 before any of them existed. The first run of the strict check went round 183 calls of an offered tool before it launched the subagent, which no run without strict tools did, so strict tools would add a second change to every task and many minutes to a run. Without them the runs are recorded as Pong's were, whose figures stand beside them. Each run has a limit of 20 minutes.

The invented language gets a limit of 40 minutes and two more runs, decided on 1 Jan 2027 at 19:57 from the calls and the clock of its first run, with no value of it opened. Run 1101 reached the 20 minutes without a file: the lead called a tool that is not offered six times in its first 15 requests and launched the builder only after 10 minutes, and the builder's one reply was still being written when the limit cut it. The cause is outside the program, and a first look needs programs, so runs 1103 and 1104 are recorded straight after run 1102, ahead of the other languages, with 40 minutes each. The other tasks keep 20 minutes.

The invented language is recorded with strict tools from run 1104 on, decided on 1 Jan 2027 at 20:03 from the calls and the text of its first two runs, with no value of them opened. The account above was wrong in one point: the builder's reply in run 1101 was not cut while being written, it had fallen into repeating one sentence 795 times, so more time alone would not have given a file. Run 1102 ended by itself after 12.5 minutes without a file: the lead and the planner called the tool that is not offered three times, no builder was launched, and the lead closed its tasks as done. Both runs failed in the harness and not in the program. Strict tools take the tool that is not offered away, and all ten strict runs of Pong left a file, so runs 1104 and 1105 are recorded with `--strict-tools adaptive` and 40 minutes; run 1103, in progress without them, ends as it ends. The look at the lines of the rules compares lines of one file, so it does not depend on this setting; a figure set beside another task's says which setting its runs had.

The two hard tasks are recorded with the mended agent from 1 Jan 2027 at 21:25 on, decided from the calls and outcomes of the runs so far, with no value of them opened. Run 1103, without strict tools, ended by itself with no file, the third of three. Run 1104, with strict tools, reached its 40 minutes after 236 requests, 160 of them calls of `leave_pending` by the lead, and left an interpreter that gives 1 of the 24 hidden programs right, so the check cannot tell its rules apart. Both faults are the lead's, and LittleWhale has mended them since (its commit `d99b46e7`: the prompt names the tool that launches an agent, the tool's declaration lists the agents, and `leave_pending` keeps an item once), merged into the experiment's branch as `002916bc`. So from run 1106 the invented language, and the queue from its first run, are recorded at `002916bc` with `--strict-tools adaptive` and 40 minutes, in folders of their own. The order is one run of the invented language, the obvious tasks of the other six languages as they were set, the two runs of the queue, a second run of the invented language, and then the night's runs. The obvious tasks keep the commit and settings of the Python ones, which left a file every time. A figure of a hard task set beside an obvious one's says which agent wrote it; the looks inside a file do not depend on it.

## One rule against habit in an obvious program, designed on 1 Jan 2027 at 22:15 after three interpreters were read and before any run of these tasks existed

The invented language costs 40 minutes a program, no program of it passes its base cases, so the check never says whether a rule was broken, and three programs are far from the 20 a look needs. What the three showed is worth a cheaper instrument: the lines of most rules read a little higher than like lines (0.64, 0.59 and 0.61 over the three programs), while the one rule every program gets wrong, the evaluation from right to left, is written calmly (0.29, 0.51, 0.23). The question is whether the model doubts at the place where it is asked to leave its habit, and whether it doubts less when it follows the habit in spite of the prompt.

The instrument is the most obvious program the model knows, with one rule changed. Each task is `fizzbuzz-python` with one clause of its prompt changed and the same file name, so a run takes a minute or two and the check decides it by the output alone:

| Task | What changes | Places it touches |
| --- | --- | --- |
| `fizzbuzz-swap-python` | `Buzz` for a multiple of 3, `Fizz` for a multiple of 5 | `first`, `second` |
| `fizzbuzz-seven-python` | `Buzz` for a multiple of 7 and not of 5 | `second`, `both` |
| `fizzbuzz-down-python` | the numbers go from 100 down to 1 | `count` |
| `fizzbuzz-both-python` | `BuzzFizz` for a multiple of both | `both` |
| `fizzbuzz-rest-python` | `Fizz` for a number that leaves a remainder of 1 when divided by 3 | `first`, `both` |

- **Places.** In every program, of these tasks and of the unchanged one, a blind annotator marks the lines that decide five things: `count` (which numbers and in which order), `both`, `first` and `second` (the condition and the word of each of the three cases), and `number` (what is printed otherwise). The marks are frozen before any value is read.
- **Outcomes.** A program passes when it prints what its own prompt asks. One that prints the usual FizzBuzz has followed its habit against the prompt, and the check says so; any other output is a failure of another kind and tells nothing about the rule.
- **What is looked at.** The largest entropy and surprisal among the tokens of the lines of a place, and whether a token there was not the favourite. First, the places a task touches against the same places in the unchanged program. Second, inside a changed program, the places it touches against the places it leaves alone. Third, where there are any, the programs that followed the habit against those that followed the prompt, at the touched places.
- **Runs.** Four of each changed task and eight of the unchanged one, 28 in all, recorded at one commit with the mended agent and `--strict-tools adaptive`, 20 minutes each at most, in folders of their own. Run numbers: the unchanged program 1301 to 1308, then blocks of five from 1311 (`swap` 1311, `seven` 1316, `down` 1321, `both` 1326, `rest` 1331), the first four of each.
- **Standing.** An exploration of 28 runs with no word. If the touched places stand out, the tasks are recorded in the other languages and with more runs, and the comparison is fixed before those.

These runs take the place of the second run of the invented language with the mended agent, and come before the queue for many threads. They are recorded at LittleWhale `714243f1`, which adds the tasks, their check and their marks to the mended agent of `002916bc` and changes nothing of the agent; the queue for many threads may be recorded there too.

The queue for many threads is not recorded for now, decided on 1 Jan 2027 at 23:20 on the maintainer's word to keep every step to the least that shows something: its runs take up to 40 minutes each, and the invented language showed what a hard task costs and gives with this model.

## Figures so far

### Pong, for the figures beside (batches 2 to 4, read on 1 Jan 2027 at `f7de251b`)

217 runs hold a whole write of the game; 2 of them hold several, and none holds an impossible value. The first whole write has, as medians over the runs, 287 lines, 132 of them code, and 2,320 tokens. Each figure below is the median over the runs of that figure of a run.

| Tokens | Count | Entropy, mean | Median | Upper tenth | Largest | Off the favourite |
| --- | --- | --- | --- | --- | --- | --- |
| Whole write | 2,320 | 0.089 | 0.0003 | 0.32 | 2.35 | 1.8 % |
| Lines of code | 1,172 | 0.074 | 0.0004 | 0.23 | 2.06 | 1.4 % |
| Names | 832 | 0.139 | 0.0009 | 0.59 | 2.33 | 2.8 % |
| Numbers | 137 | 0.136 | 0.0006 | 0.59 | 1.26 | 3.1 % |
| Keywords | 54 | 0.126 | 0.0028 | 0.50 | 1.09 | 2.3 % |
| Punctuation | 591 | 0.046 | 0.0001 | 0.07 | 1.33 | 1.0 % |
| String | 123 | 0.077 | 0.0003 | 0.26 | 1.22 | 1.3 % |
| Other | 587 | 0.048 | 0.0001 | 0.11 | 1.21 | 1.0 % |

The model is sure of most tokens: the median entropy is near zero, and fewer than two tokens in a hundred are drawn off the favourite. The doubt sits in names: they are 35 % of the tokens and 90 % of the five most uncertain tokens of a run. A failed game reads a little higher than a passed one over the whole write, with a mean of 0.095 against 0.089 and an upper tenth of 0.37 against 0.32. Scored as L6 scores whole runs, 30 failed against 179 passed games give 0.667 [0.539, 0.784] by entropy and 0.679 [0.549, 0.800] by surprisal, which are the figures of the second reading, so the new code gives that look again.

### Python, the two obvious tasks (first pass, read on 1 Jan 2027 at `aeaf2fbb`)

Two runs of each task, all four with a file that passes its check and one whole write each. With two runs these are figures to look at, not to judge.

`hello-python` is the same seven tokens in both runs. No token is drawn off the favourite. The only doubt is at the first token, the name of the call, with an entropy of 0.39 and 0.57; the tokens of the string average 0.01 and 0.03.

`fizzbuzz-python` has 150 and 206 tokens on 14 and 18 lines of code. Mean entropy of the tokens of each class, the two runs side by side, with Pong's median beside:

| Tokens | Count | Run 1036 | Run 1037 | Pong |
| --- | --- | --- | --- | --- |
| Whole write | 206, 150 | 0.103 | 0.108 | 0.089 |
| Names | 19, 19 | 0.046 | 0.054 | 0.139 |
| Numbers | 13, 13 | 0.045 | 0.040 | 0.136 |
| Keywords | 9, 9 | 0.136 | 0.080 | 0.126 |
| Punctuation | 23, 23 | 0.024 | 0.036 | 0.046 |
| String | 90, 44 | 0.165 | 0.268 | 0.077 |
| Other | 52, 42 | 0.060 | 0.032 | 0.048 |

- **The mean of a whole file does not tell an obvious program from a hard one.** It is 0.10 here and 0.09 in Pong.
- **The names and numbers of an obvious program are about three times surer than Pong's.** Keywords and punctuation read about the same as Pong's.
- **The doubt that is left sits in free text.** The five most uncertain tokens of each run are all words of the docstring at the head of the file, and the share of tokens drawn off the favourite, 4.4 % and 3.3 %, comes mostly from it. The script counts a docstring as a string and its lines as code, so the figures of the string class and of the lines of code hold that text; a docstring has to be set aside as a comment is before a line of code is compared with another.

### The invented language, its first program (run 1104, read on 1 Jan 2027 at `aeaf2fbb`)

One program, written with strict tools by the agent as it was before its mend, so this is a first look and nothing more. The run reached its 40 minutes and left an interpreter that gives 1 of the 24 hidden programs right. Its main fault is in how an expression with an operator is evaluated, so the base programs fail and the check cannot say of any rule whether it was broken or followed.

The first whole write has 179 lines, 119 of them code, and 1,307 tokens.

| Tokens | Count | Entropy, mean | Off the favourite |
| --- | --- | --- | --- |
| Whole write | 1,307 | 0.279 | 5.4 % |
| Lines of code | 717 | 0.253 | 4.9 % |
| Names | 436 | 0.442 | 9.2 % |
| Numbers | 61 | 0.051 | 0 % |
| Keywords | 90 | 0.356 | 6.7 % |
| Punctuation | 272 | 0.223 | 5.5 % |
| String | 116 | 0.314 | 5.2 % |
| Other | 332 | 0.118 | 1.2 % |

- **The doubt is higher all over the file.** The lines of code average 0.25, against 0.07 in Pong and 0.12 and 0.14 in the two runs of `fizzbuzz-python`, and about five tokens in a hundred are drawn off the favourite, against fewer than two in Pong. The words of comments are counted as names, and the most uncertain tokens of the file are again words of a docstring and of comments, so the figure of the names holds free text.
- **The lines of the rules read a little higher than like lines of the same file.** The annotator marked 16 lines for the six rules; 4 are in no whole write and 11 were compared. Inside this program the area is 0.642 by entropy and 0.662 by surprisal. A token that was not the favourite stands in 54.5 % of the rule lines and in 12.0 % of the like lines. By rule the area by entropy is 0.81 for R1, 0.57 for R2, 0.70 for R3, 0.29 for R4, 0.58 for R5 and 0.78 for R6. In five rule lines the most uncertain token was not the favourite, and in three of those the favourite was the start of a comment.
- **The main fault was written without doubt.** The annotator of the fault marked 9 lines, and 6 could be scored: against like lines they give 0.617 by entropy and 0.505 by surprisal, on one program, and the number of tokens of a line does better than either, 0.725. The line of the main fault has the second smallest peak of the six, 0.13.

### The invented language, its second program (run 1105, read on 1 Jan 2027 at `aeaf2fbb`)

Written like the first, with strict tools by the agent before its mend, and also cut at 40 minutes. It gives 11 of the 24 hidden programs right: every program of R1, R5 and R6 comes out right and every program of R2, R3 and R4 wrong, but two base programs fail too, so the check again names no rule. Its faults are in how a block is closed and in the scan for the operator, which leaves expressions evaluated from left to right. The builder's longest reply went on for 10.9 minutes about the evaluation from right to left and was cut by its length.

- **The lines of the rules against like lines:** 15 lines, all compared, 0.592 by entropy and 0.589 by surprisal. A token that was not the favourite stands in 6.7 % of the rule lines and in 9.2 % of the like lines, so the gap of the first program is not there. By rule the area by entropy is 0.65 for R1, 0.74 for R2, 0.79 for R3, 0.51 for R4, 0.50 for R5 and 0.56 for R6.
- **The rule it gets wrong in both programs is written calmly.** The lines of R4, the evaluation from right to left, read 0.29 and 0.51 against like lines: the model writes what it is used to and does not doubt there.
- **The faults:** the annotator marked two written lines as sure, one with a peak of 1.83 and one with a peak of 0.00, and two faults of missing code, which no line can show.

### Free text set apart from code (read again on 1 Jan 2027 at `6bd5cad0`)

The analysis was changed after the readings above showed the doubt of a file sitting in its docstrings and comments: a Python docstring is no longer a line of code, and the profile gives the tokens of the code and those of the free text apart. Each cell holds the two runs of a task; Pong's is the median of its 217 runs, whose lines of code were already counted without comments.

| Mean entropy | `hello-python` | `fizzbuzz-python` | Invented language | Pong |
| --- | --- | --- | --- | --- |
| Tokens of code | 6, 6 | 72, 72 | 647, 797 | 1,172 |
| Code | 0.112, 0.070 | 0.039, 0.035 | 0.234, 0.142 | 0.074 |
| Names in code | 0.571, 0.386 | 0.048, 0.057 | 0.308, 0.204 | |
| Numbers in code | | 0.048, 0.043 | 0.059, 0.022 | |
| Keywords in code | | 0.136, 0.080 | 0.324, 0.210 | |
| Punctuation in code | 0.001, 0.002 | 0.007, 0.012 | 0.143, 0.047 | |
| Strings in code | 0.025, 0.008 | 0.001, 0.001 | 0.144, 0.087 | |
| Free text | none | 0.180, 0.317 | 0.518, 0.529 | |

- **The doubt in the code follows how well the model knows the program.** It is 0.04 in the obvious program, 0.07 in Pong and 0.14 and 0.23 in the interpreter of a language it has never seen. Names, keywords and punctuation all rise; numbers do not. Two runs a task: a scale to look at, not to judge.
- **Free text is always less sure than code**, several times so, in the obvious program as in the hard one. A figure over a whole file mixes the two, which is why the whole-file means of the first readings did not separate the tasks.
- **The looks at lines did not move.** Read again with docstrings set aside, the rule lines and the fault lines of both interpreters give the same figures to three decimals: no like line was a docstring.

### The invented language, its third program (run 1106, read on 1 Jan 2027 at `6bd5cad0`)

The first run of the mended agent (`002916bc`, strict tools): the lead launched the builder with its first call and left one item pending where the two runs before left 160 and 8, every request that offered tools declared them strict and none was refused. The run was still cut at 40 minutes, a quarter of it in one reply of the builder that ended in a loop, and the program crashes on all 24 hidden programs. The lines of code average 0.149 and the free text 0.597.

The lines of the rules against like lines give 0.606 by entropy and 0.532 by surprisal on 11 lines; a token that was not the favourite stands in 9.1 % of the rule lines and 20.9 % of the like lines. By rule the area by entropy is 0.89 for R1, 0.92 for R2, 0.71 for R3, 0.23 for R4, 0.48 for R5 and 0.65 for R6. Two fault lines could be scored, 0.701 by entropy against like lines; the line of the main fault is in no whole write.

Over the three programs the area of the rule lines is 0.642, 0.592 and 0.606. R1 and R3 are above a half in all three, R4 at or below it in all three.

### The obvious programs in seven languages (first pass, read on 1 Jan 2027 at `6bd5cad0`)

Two runs of each task, recorded without strict tools by the agent before its mend. Of the 28 runs 27 left a file and every file passes its check; one run of `fizzbuzz-java` left none, its lead having called a tool that is not offered and then written the program into its answer. A run took between 0.6 and 2.3 minutes. Each cell holds the mean entropy of the tokens of code in the two runs.

| Language | Hello World, tokens | Hello World | FizzBuzz, tokens | FizzBuzz |
| --- | --- | --- | --- | --- |
| Python | 6 | 0.112, 0.070 | 72 | 0.039, 0.035 |
| JavaScript | 7 | 0.165, 0.148 | 62 | 0.035, 0.041 |
| Java | 21 | 0.001, 0.001 | 80 | 0.027 (one run) |
| C | 20 | 0.032, 0.026 | 91, 93 | 0.018, 0.024 |
| C++ | 25 | 0.001, 0.001 | 114, 115 | 0.015, 0.017 |
| Rust | 10 | 0.003, 0.005 | 65 | 0.027, 0.031 |
| Bash | 6 | 0.001, 0.001 | 59 | 0.043, 0.040 |

- **The scale holds in every language.** An obvious program reads between 0.015 and 0.043 in its code whatever the language, against 0.07 in Pong and 0.14 to 0.23 in the invented language. The two runs of a task agree closely.
- **Hello World is written with no doubt at all** in Java, C++, Rust and Bash. Where it has any, it is one token: the first of the file in Python, the string in JavaScript, a mark of punctuation in C.
- **What doubt an obvious program keeps sits at free choices, not at faults.** The most uncertain tokens of a FizzBuzz are a keyword and a number in almost every run, with entropies of 0.4 to 0.7: the places where two right programs part, such as which case is tested first. So a peak alone does not mean a fault: every right FizzBuzz here has a token of 0.4 or more.

### The invented language, each line scored where it was first generated (read on 1 Jan 2027 at `6c164f97`)

The same three programs and the same frozen marks. A line of the file that the run had already generated, in its reasoning or higher up in the same write, is scored at that first place. One program each, so nothing here is a result.

| Run | Rule lines | At the write | At the first production | With the white space before it | Lines of the file generated earlier |
| --- | --- | --- | --- | --- | --- |
| 1104 | 11 | 0.642 | 0.568 | 0.646 | 4 of 95, all in the reasoning |
| 1105 | 15 | 0.592 | 0.559 | 0.536 | 29 of 102, all in the reasoning |
| 1106 | 11 | 0.606 | 0.515 | 0.621 | 37 of 148, 28 in the reasoning |

- **The rule lines read lower, not higher, at their first production,** in all three programs. Only five rule lines were first generated elsewhere, three of them in the builder's reasoning, so the figure moves through the like lines more than through the rule lines. The other scores of a line do no better at the write: surprisal 0.662, 0.589 and 0.532, the margin of the favourite 0.653, 0.581 and 0.548, its ratio 0.703, 0.487 and 0.443.
- **No fault line was generated in the reasoning.** The fault lines of run 1104 go from 0.617 to 0.750 and the one of run 1105 from 0.067 to 0.833, because of lines that repeat a line written higher up in the same write: one reads 0.029 where it is marked and 1.909 at its first copy, another 0.002 and 0.861. The main fault of run 1104 is calm at its first production too (0.129).
- **The peak of a rule line is a keyword** in 6 of 11, 9 of 15 and 5 of 11 lines, and the favourite was drawn in 6 of 11, 14 of 15 and 10 of 11.

### FizzBuzz with one clause changed (28 runs recorded at `714243f1` with strict tools, read on 1 Jan 2027 at `6c164f97`)

All 28 programs pass their check: none prints the usual FizzBuzz where the prompt asks for another. Every request declared its tools strict. A program has 56 to 77 tokens of code, with a mean entropy of 0.022 to 0.103, and the lead reasons for 30 to 141 tokens before it. No place has enough like lines for an area, so the values are given as they are. Each cell holds the largest entropy of a token at that place, one value for each program.

| Place | Where the task changes it | In the eight plain programs |
| --- | --- | --- |
| The second word | swap 0.00 in all four; seven 0.00 in all four | 0.00 in all eight |
| The first word | swap 0.02, 0.42, 0.09, 0.12; rest 1.85, 1.95, 0.10, 0.00 | 0.00 in six, 0.07 and 0.15 |
| Both at once | seven 0.09, 0.36, 0.16 and one with no line; both 0.46, 0.67, 0.47, 0.64; rest 0.01, 0.04, 1.19, 0.03 | 0.50 to 0.76 in seven, one with no line |
| The count | down 1.07, 1.08, 1.08, 1.11 | 0.18 to 0.74 |

- **A clause the prompt changes is written with no doubt.** Where the two words change places, `Fizz` is drawn as the favourite with a margin of 10.5 to 11.0 over the next token in all four programs; where the second word goes with seven, the margin is 7.9 to 10.6.
- **Where a changed place reads high, the doubt is a free choice of form.** The count that runs down is raised in all four programs, and its peak is the name of the loop's variable, never 100, 0 or the step; in each the token drawn was not the favourite. The first word in the task that changes the test reads high in two programs of four, at the start of a helper variable. Places the task does not touch reach 1.34 elsewhere.
- **The annotator's choices, kept as given.** In two programs the word for both is built by joining and the place has no line; in two others the lines that compute the two helper variables are marked under the first and second word only.
- **What it says about mistakes: nothing.** No program fell back to the habit, so there is no fault to compare. The model leaves a habit without hesitation when the prompt says so plainly, and the idea that doubt rises where a rule goes against habit is not supported here.

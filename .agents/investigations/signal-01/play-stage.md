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

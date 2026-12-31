# Investigation journal

> **Speeds in these entries are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again) The decisions stand as recorded until the new figures arrive.

Read this index before starting an investigation. It lists every question the project has studied, why, and how it ended. Rejected and inconclusive work stays here so that the next contributor builds on it.

An investigation is any work whose purpose is to answer a question before a decision: a performance hypothesis, a comparison with another engine, a feasibility study or a diagnostic. The [research method](../../modules/research.md) explains how to design and measure one. This journal is where its record lives. The [development log](../notes/README.md) records each change that landed.

## Before you start

1. Search this index and the entries for your subject, the files you plan to touch and the switch or kernel names involved.
2. If an entry covers the question, read it and its evidence. Continue that entry when your work repeats or extends it. Open a follow-up entry and link both ways when the question, scope or protocol differs.
3. If the entry is Rejected, Inconclusive or Unrecorded, start only if you can name what changed since its last decision. Write that in the new record.
4. If no entry covers the question, add one with status Open **before implementation**, in the same commit as your first work on it.

## Keep the entry current

Each investigation has one file in this folder named after its ID in lower case, such as `tile-01.md`, and one row in the index below. Use a short uppercase topic and a two-digit number. An ID is permanent. Keep the IDs used in earlier reports and code as aliases.

Begin the file with its heading and one status line.

```markdown
# TILE-01 · Reuse a decoded tile

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23
```

Follow it with these sections.

| Section | What belongs here |
| --- | --- |
| Reason | The observation or request that raised the question, and who asked |
| Explanation | The mechanism, the prediction and the [experiment record](../../modules/research.md#2-turn-a-clue-into-a-hypothesis) for a measured hypothesis |
| Evidence | Links to code, tests, reports, raw data locations, issues and pull requests. Name each missing item |
| History | One dated line for the opening and for every change of stage or status, with the reason |
| Next step | The next decisive test and the condition for reopening |

Change the status line, the History section and the index row in the same commit as the work that caused the change. [The documentation check](../../scripts/README.md) requires the index link and exactly one status line in each entry.

| Status | Meaning |
| --- | --- |
| Open | The question is recorded and work is planned or in progress |
| Confirmed | The effect passed its prespecified checks at the named scope |
| Rejected | A decisive observation refuted the prediction or violated a required invariant |
| Inconclusive | The instrument, sample or coverage leaves the question open |
| Unrecorded | The work predates the journal, its record of method or outcome is missing, and the entry is closed as it stands |

The research method [defines Confirmed, Rejected and Inconclusive](../../modules/research.md#6-close-the-loop). Unrecorded applies only to entries backfilled from code. The maintainer closed those entries on 23 December 2026: the missing record stays missing and the technique stands as shipped. Leave such an entry as it is. To measure its technique, open a new entry and link both ways.

## Index

Entries dated before 23 December 2026 were backfilled from the repository at `ea92652`. Their reasons are reconstructed from code and guides where the original record is missing, and each entry says so.

### Whole engine and service

| ID | Question | Status | Scope |
| --- | --- | --- | --- |
| [TESTBED-01](testbed-01.md) | Why does the same Mac give different times, and what holds its speed? | Confirmed | Mac mini with M5 Pro, LWIE and Splash |
| [FAN-01](fan-01.md) | How can LWIE hold the Mac in its fastest state by itself? | Open | `lwied` on Apple M5 Pro |
| [SIGNAL-01](signal-01.md) | Does the model's own uncertainty about each token show where an agent goes wrong? | Open | Chat route of `lwied`, Qwen3.5 with OmniCoder-9B on M5 Pro, LittleWhale's Mini Coder |
| [STOCK-01](stock-01.md) | How does loaded LWIE 0.0.1 compare with stock llama.cpp across context sizes? | Inconclusive | OmniCoder-9B Q8_0, M5 Pro, SDK |
| [STOCK-02](stock-02.md) | How does the current LWIE compare with 0.0.1 and stock llama.cpp? | Open | OmniCoder-9B Q8_0, M5 Pro, SDK |
| [STOCK-03](stock-03.md) | How does LWIE compare with stock llama.cpp when every process starts from the same condition? | Confirmed | OmniCoder-9B Q8_0, M5 Pro, SDK |
| [PARALLEL-01](parallel-01.md) | Does aggregate generation scale with concurrent native sequences? | Inconclusive | 1 to 8 lanes, 10K and 50K |
| [PARITY-01](parity-01.md) | Why does the 10K conversation diverge from stock at output token 770? | Inconclusive | Greedy, 131,072 positions |
| [ENERGY-01](energy-01.md) | Can the benchmark report energy per token? | Inconclusive | Benchmark instruments |
| [SDK-01](sdk-01.md) | Do the SDK and HTTP service add latency over the standalone Metal path? | Inconclusive | 100K prompt, 1 ms target |
| [BOUNDARY-01](boundary-01.md) | What does one call through the V1 module boundary cost? | Confirmed | Synthetic module, host CPU |
| [SPLASH-01](splash-01.md) | Which Splash techniques should LWIE adopt? | Open | Qwen3.5 and a future Qwen4 module |
| [SPLASH-02](splash-02.md) | Which way of preparing Q8_0 weights shortens prompt processing with equal outputs? | Confirmed | Qwen3.5 on Apple M5 Pro, FP16 prefill |
| [SPLASH-03](splash-03.md) | Does an int8 K/V cache speed long-context generation with equal outputs? | Open | Qwen3.5 on Apple M5 Pro, 100K context |
| [SPLASH-04](splash-04.md) | Does the adaptive MTP loop serve every request with outputs equal to plain steps and at least twice the generation rate? | Confirmed | Qwen3.5 plugin on Apple M5 Pro, greedy and sampled |
| [SPLASH-05](splash-05.md) | Can Qwen4-35B-A3B run on 24 GiB with resident slots for frequent experts and direct SSD reads for the rest? | Open | Future Qwen4 module on Apple M5 Pro |
| [SPLASH-06](splash-06.md) | Does a block-diffusion draft model beat the model's own prediction head per verified pass? | Open | Qwen3.5 on Apple M5 Pro |
| [SPLASH-07](splash-07.md) | Do the attention and recurrent projections read slower than the feed-forward tensors because they keep GGUF order? | Open | Qwen3.5 on Apple M5 Pro, decode |
| [PREFIX-01](prefix-01.md) | Does resuming after a shared prompt prefix shorten a follow-up request with equal outputs? | Confirmed | Qwen3.5 plugin on Apple M5 Pro, one sequence |
| [EMBED-01](embed-01.md) | Can one resident model serve embeddings beside generation? | Confirmed | SDK, module interface, daemon |

### Qwen3.5 on Apple M5 Pro · generation

| ID | Question | Status | Scope |
| --- | --- | --- | --- |
| [PAIR-01](pair-01.md) | Do the first projection cache and five-bit screen speed up an ordinary pair? | Inconclusive | Two sampled 10K lanes |
| [DECODE-01](decode-01.md) | Do fused residual, feed-forward and recurrent-gate kernels cut per-token traffic? | Unrecorded | Single-token decode |
| [VOCAB-01](vocab-01.md) | Can the vocabulary step skip rows that cannot win and stay exact? | Unrecorded | Q8_0 output head, greedy and top-k |
| [KV-01](kv-01.md) | Does FP16 K/V storage keep outputs and reduce attention traffic? | Unrecorded | Attention cache |
| [ATTN-01](attn-01.md) | Which single-row attention reader is fastest: legacy, shared, serial or split chunks? | Unrecorded | Decode attention |
| [ATTN-02](attn-02.md) | From which context length does the matrix reader beat the chunked reader? | Unrecorded | Lanes of 1 to 8 rows |
| [ATTN-03](attn-03.md) | Does one read of the K/V caches for all the rows of a pass save time with the same bits? | Rejected | Qwen3.5 on Apple M5 Pro, passes of 2 to 8 rows |
| [ATTN-04](attn-04.md) | Can a session with a head read attention by the matrix units in every step? | Open | Qwen3.5 on Apple M5 Pro, plain steps and passes up to 100,000 positions |
| [ATTN-05](attn-05.md) | Can the matrix reader give the tokens of the chunked reader? | Open | Qwen3.5 on Apple M5 Pro, sessions with a head |
| [SPEC-01](spec-01.md) | What does a multi-position pass cost relative to a plain step? | Unrecorded | Passes of 2, 4, 8 and 16 positions |
| [SPEC-02](spec-02.md) | Does a suffix-lookup proposer make speculative generation faster? | Unrecorded | Greedy and sampled generation |
| [SPEC-03](spec-03.md) | Do passes of eight rows cost about what one row does in the matrix units? | Confirmed | Joint passes of several requests |
| [SPEC-04](spec-04.md) | Do eight requests gain from drafts in passes of sixteen rows? | Confirmed | Eight requests at once with MTP |
| [SPEC-05](spec-05.md) | Do passes of up to thirty-two rows, stored FP16 rows and overlapped lanes put two to eight requests clearly ahead? | Confirmed | Two to eight requests at once |
| [SPEC-06](spec-06.md) | Do passes of five and six rows at their own width beat paying for eight? | Confirmed | One request with MTP, and joint passes of up to four |
| [SEQ-01](seq-01.md) | Is advancing two sequences together faster than one after the other? | Unrecorded | Native sessions with two lanes |
| [MTP-01](mtp-01.md) | How does fixed four-token MTP compare with stock draft-mtp? | Inconclusive | `bench-mtp` build |
| [MTP-02](mtp-02.md) | Which draft vocabulary, catch-up and prompt policy make the adaptive MTP loop pay? | Unrecorded | Compute library only |
| [MTP-03](mtp-03.md) | Do paired MTP runs leave exact, resumable state at terminal outputs? | Unrecorded | Two lanes with the head |

### Qwen3.5 on Apple M5 Pro · prompt processing

| ID | Question | Status | Scope |
| --- | --- | --- | --- |
| [PREFILL-01](prefill-01.md) | Does layer-major block prefill beat serial prompt steps, and at which width? | Unrecorded | Blocks of 1,024 to 4,096 positions |
| [PREFILL-02](prefill-02.md) | Does splitting FP32 projections between CPU and GPU help? | Unrecorded | Opt-in hybrid path |
| [PREFILL-03](prefill-03.md) | Do FP16 operands and fused activation stores speed up prefill within tolerance? | Unrecorded | Default prompt path |
| [PREFILL-04](prefill-04.md) | Which prompt attention kernel should each block use? | Unrecorded | Block, head-major, register and device-query variants |
| [PREFILL-05](prefill-05.md) | Do a first-layer dictionary and multi-row delta kernels remove repeated recurrent work? | Unrecorded | Recurrent layers during prefill |
| [PREFILL-06](prefill-06.md) | Which routes shorten short prompts, for generation with equal outputs and for embeddings within tolerance? | Confirmed | Prompts below about 1,000 positions |
| [PREFILL-07](prefill-07.md) | Why do five device checks of the prompt path fail? | Confirmed | Device checks on Apple M5 Pro |
| [PREFILL-08](prefill-08.md) | Why does oMLX read a prompt sooner than LWIE? | Open | Prompts of 10,000 tokens and more |

### Qwen4 on Apple M5 Pro

| ID | Question | Status | Scope |
| --- | --- | --- | --- |
| [QWEN4-10](qwen4-10.md) | How fast is Splash with Qwen4-35B-A3B and how much memory does it hold? | Confirmed | Splash 1.9.1 on Apple M5 Pro, launch settings of issue #41 |
| [QWEN4-11](qwen4-11.md) | Do Splash's teacher-forced logits give a stable reference for the 98% fidelity? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 |
| [QWEN4-12](qwen4-12.md) | Where does a Splash decode cycle spend its time on this Mac? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1, decode of code prompts. Prose and 8 rows on a short prompt stay open |
| [QWEN4-13](qwen4-13.md) | Which exact token sequence does the Splash launch feed Qwen4 for a chat request? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 |
| [QWEN4-14](qwen4-14.md) | Does LWIE's own scalar pass agree with Splash at 98% of the positions? | Confirmed | Qwen4-35B-A3B, CPU, one text sequence |
| [QWEN4-15](qwen4-15.md) | How concentrated is expert routing, and how many uses miss at a given number of resident experts? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, offline replay |
| [QWEN4-16](qwen4-16.md) | Does the model's own prediction block draft better than DFlash2? | Open | Qwen4-35B-A3B UD-IQ4_XS, one sequence |
| [QWEN4-17](qwen4-17.md) | Can the top 20 be selected exactly without scoring the whole Q6_K head? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 8 rows |
| [QWEN4-18](qwen4-18.md) | Can an expert pass run on the file's own bytes at the speed of a rearranged expert? | Rejected | Routed experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-19](qwen4-19.md) | Do 32 interleaved rows make an expert pass faster? | Confirmed | Routed experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-20](qwen4-20.md) | Do separate planes of codes and scales make an expert pass faster? | Rejected | Routed experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-21](qwen4-21.md) | Does one dispatch for all experts of a block beat one for each? | Confirmed | Routed experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-22](qwen4-22.md) | Do 4-bit weights read by the matrix units make the down product faster? | Confirmed | Routed experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-23](qwen4-23.md) | Do smaller SIMD groups and the longest experts first shorten the waits of a block? | Confirmed | Routed and shared experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-24](qwen4-24.md) | Does one dispatch for both products of an expert remove a wait? | Confirmed | Routed and shared experts of Qwen4-35B-A3B, isolated kernels, every expert resident |
| [QWEN4-25](qwen4-25.md) | What do missing experts cost a step, beside SSD reads? | Confirmed | Routed and shared experts of Qwen4-35B-A3B, isolated kernels. The layout only: the predicted place of the conversion failed |
| [QWEN4-26](qwen4-26.md) | Is the expert pass faster than Splash's in one program? | Rejected | Routed and shared experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-27](qwen4-27.md) | What do waits between dependent dispatches cost? | Rejected | Routed and shared experts of Qwen4-35B-A3B, isolated kernels |
| [QWEN4-28](qwen4-28.md) | Where does 1 GB above Splash's memory gain the most tokens per second? | Confirmed | Splash 1.9.1 with Qwen4-35B-A3B on Apple M5 Pro, temperature 0. LWIE's own loop stays open |
| [QWEN4-30](qwen4-30.md) | Is the memory plan of the first Qwen4 version livable? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, resident memory without inference, with the engine's own expert store |
| [QWEN4-42](qwen4-42.md) | Does the speculation loop generate faster than Splash with the text the target would give? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, one sequence, sampled and greedy |
| [QWEN4-66](qwen4-66.md) | Where does a decode cycle of LWIE spend its time on Qwen4? | Open | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 16 rows |
| [QWEN4-31](qwen4-31.md) | Do LWIE's dense products reach Splash's bandwidth from 1 to 16 rows? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, isolated kernels |
| [QWEN4-32](qwen4-32.md) | Does a block run faster as few fused dispatches than as many small ones? | Open | Qwen4-35B-A3B UD-IQ4_XS, the dense part of the 40 blocks |
| [QWEN4-33](qwen4-33.md) | Can one read and one write of the recurrent state serve all the rows of a tree? | Confirmed | Qwen4-35B-A3B, isolated kernel, 1 to 16 rows |
| [QWEN4-48](qwen4-48.md) | Does writing the recurrent state in some passes only save time? | Confirmed | Qwen4-35B-A3B, isolated kernel, 1 to 16 rows |
| [QWEN4-49](qwen4-49.md) | Which experts are worth reading before a block of Qwen4 asks for them? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, the start of a reply |
| [QWEN4-56](qwen4-56.md) | Do the route and the sum of the expert step cost less when threadgroups share the rows? | Confirmed | Expert step of Qwen4-35B-A3B, 40 blocks as a chain |
| [QWEN4-65](qwen4-65.md) | What does a pass pay for changing from one kernel to the next? | Confirmed | Whole passes of Qwen4-35B-A3B on Apple M5 Pro |
| [QWEN4-34](qwen4-34.md) | How fast can the rows of a pass attend over int8 keys and values without a step that joins partial sums? | Confirmed | Qwen4-35B-A3B on Apple M5 Pro, up to 2,051 tokens |
| [QWEN4-35](qwen4-35.md) | How long does a missing expert take from the SSD to its slot? | Confirmed | Routed experts of Qwen4-35B-A3B, the store alone |
| [QWEN4-36](qwen4-36.md) | Can the device run the expert step without waiting for the host? | Confirmed | Expert step of Qwen4-35B-A3B, 40 blocks as a chain |
| [QWEN4-50](qwen4-50.md) | How much time do the ends of heavy dispatches lose, and can the next dispatch start inside them? | Rejected | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 8 rows |
| [QWEN4-67](qwen4-67.md) | What keeps the chained expert pass from the bandwidth? | Confirmed | Routed and shared experts of Qwen4-35B-A3B, 1 to 8 rows |
| [QWEN4-71](qwen4-71.md) | Do the dispatches of a pass lose time because they end on few cores? | Rejected | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows |
| [QWEN4-37](qwen4-37.md) | Do the n-gram rows arrive before the pass that needs them, and how large a cache do they need? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, n-gram stage on Apple M5 Pro |
| [QWEN4-38](qwen4-38.md) | Do the head, the best 20 and the sampler fit in the time Splash's head takes? | Open | Qwen4-35B-A3B UD-IQ4_XS, isolated kernels |
| [QWEN4-41](qwen4-41.md) | Does LWIE's DFlash2 run guess as the scalar reference, and in less time than Splash's? | Open | DFlash2 for Qwen4-35B-A3B, eight rows, one sequence |
| [QWEN4-72](qwen4-72.md) | Can the draft's run lose the time that it spends beyond its reads, outside the head? | Confirmed | DFlash2 for Qwen4-35B-A3B on Apple M5 Pro, eight rows, one sequence |
| [QWEN4-73](qwen4-73.md) | Can a mixer's kernel run inside the product that feeds it? | Open | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 8 rows |
| [QWEN4-40](qwen4-40.md) | What does a checked row cost in a pass of Qwen4? | Open | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows |
| [QWEN4-39](qwen4-39.md) | Does the plain step give Splash's predictions, and in what time? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one token a pass |
| [QWEN4-69](qwen4-69.md) | What does the model lose if a block leaves out its weakest routed experts? | Open | Scalar reference of Qwen4-35B-A3B against Splash |
| [QWEN4-58](qwen4-58.md) | Does the residency set on the queue delay every command? | Confirmed | Qwen4-35B-A3B on Apple M5 Pro, commands of a plain step |
| [QWEN4-53](qwen4-53.md) | Do guesses copied from the request's own text make generation faster? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, replies that repeat their text |
| [QWEN4-57](qwen4-57.md) | What makes a missing Qwen4 expert cost 0.36 to 0.47 ms in a pass, and how much of it can go? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, the expert step with the store |
| [QWEN4-43](qwen4-43.md) | Can LWIE read a prompt as fast as Splash? | Open | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one prompt |
| [QWEN4-75](qwen4-75.md) | What does the long history cost a Qwen4 prompt, and how much of it can go? | Open | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, rows that see more than 2,051 tokens |
| [QWEN4-79](qwen4-79.md) | Can the routed experts of a prompt chunk run at the rate of the matrix units? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-84](qwen4-84.md) | Can the attention of a prompt run without stored scores, near the rate of the matrix units? | Confirmed | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-76](qwen4-76.md) | How fast can the recurrent state of a Qwen4 prompt go through its rows? | Open | Qwen4-35B-A3B UD-IQ4_XS, prompt pass on Apple M5 Pro |
| [QWEN4-77](qwen4-77.md) | What do the router and the sort of the routes cost a Qwen4 prompt? | Confirmed | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-78](qwen4-78.md) | Can the mixes of a Qwen4 prompt take half their time? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts of 4,000 and 32,000 tokens |
| [QWEN4-44](qwen4-44.md) | What does a pass pay to choose 512 blocks in a long context? | Open | Qwen4-35B-A3B on Apple M5 Pro, 2,052 to 131,072 tokens |
| [QWEN4-47](qwen4-47.md) | Is the first version of LWIE faster than Splash on Qwen4, with its fidelity and inside the memory ceiling? | Confirmed for speed, fidelity and the memory ceiling. The rule on swap fails | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one request |
| [QWEN4-46](qwen4-46.md) | What does reusing the start of a Qwen4 prompt save, and what do its copies cost? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one conversation, one and three copies |
| [QWEN4-51](qwen4-51.md) | Do LWIE's dense products lose to Splash's from 4 rows, and would BF16 rows close the gap? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS, isolated kernels and whole passes |
| [QWEN4-62](qwen4-62.md) | Does the draft guess faster from a short list of tokens? | Open | DFlash2 for Qwen4-35B-A3B on Apple M5 Pro, one sequence |
| [QWEN4-64](qwen4-64.md) | Can the choice of 512 blocks cost little more than reading its keys? | Open | Qwen4-35B-A3B on Apple M5 Pro, 2,052 to 131,072 tokens |
| [QWEN4-74](qwen4-74.md) | How far are the dense products of a prompt from the matrix units' peak? | Open | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-80](qwen4-80.md) | Do rows of 8 bits make the routed experts of a prompt faster than BF16 allows? | Rejected | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-88](qwen4-88.md) | What does a Qwen4 prompt wait for on the SSD, and what hides it? | Confirmed | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts from 512 tokens on |
| [QWEN4-81](qwen4-81.md) | Which form of the routed experts suits a prompt chunk of 32 to 512 rows? | Rejected | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 32 to 2,048 rows |
| [QWEN4-82](qwen4-82.md) | What makes a prompt chunk of 17 to 512 rows slow outside its routed experts? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 16 to 2,048 rows |
| [QWEN4-83](qwen4-83.md) | Can a prompt tell by its first blocks how to read its experts? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts of 65 to 1,025 tokens |
| [QWEN4-86](qwen4-86.md) | Do the routed experts run faster from Splash's order of the codes? | Rejected | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, replies of 1 to 8 rows and prompt chunks |
| [QWEN4-90](qwen4-90.md) | Where can the routed experts of a long prompt still save time? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompt chunks of 256 to 2,048 rows |
| [QWEN4-97](qwen4-97.md) | Can the prompt pass give the first token itself? | Confirmed | First token of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts and turns of two tokens or more |
| [QWEN4-98](qwen4-98.md) | Does the scan of a Qwen4 prompt's state wait for its registers? | Rejected | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-99](qwen4-99.md) | Should a prompt leave the experts of its last tokens in the store? | Rejected | First tokens of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro |
| [QWEN4-100](qwen4-100.md) | Can a prompt work in the memory that the expert store already has? | Confirmed | First two tokens of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro |
| [QWEN4-101](qwen4-101.md) | Can a short prompt read experts before it knows that it needs them? | Confirmed | Prompts and turns of up to 511 new tokens, Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro |
| [QWEN4-102](qwen4-102.md) | Up to how many tokens is guessing better than reading every expert ahead? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts and turns of 24 to 940 new tokens |
| [QWEN4-103](qwen4-103.md) | Do both products of an expert in one dispatch shorten a short prompt? | Rejected | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts of 32 to 256 tokens |
| [QWEN4-104](qwen4-104.md) | Do the kernels of a Qwen4 prompt outside the matrix units run beside the products of another chunk? | Inconclusive | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-95](qwen4-95.md) | Can a long prompt choose its blocks from fewer near scores? | Confirmed | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, rows that see more than 2,051 tokens |
| [QWEN4-68](qwen4-68.md) | Can the weights of the next product be read while the small kernels before it run? | Rejected | Qwen4-35B-A3B UD-IQ4_XS, passes of 1, 2, 4 and 8 rows |
| [QWEN4-91](qwen4-91.md) | What keeps the router of a Qwen4 prompt from the rate of the matrix units? | Confirmed | Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows |
| [QWEN4-94](qwen4-94.md) | Must the first token of a Qwen4 prompt wait for the draft? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS with DFlash2, Apple M5 Pro |
| [QWEN4-45](qwen4-45.md) | What does serving a Qwen4 request through the SDK and HTTP cost over the engine alone? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, short prompts, replies of 1,024 tokens |
| [QWEN4-52](qwen4-52.md) | Which ways to guess are worth their time, on recorded texts? | Open | Qwen4-35B-A3B UD-IQ4_XS, recorded replies with modeled times |
| [QWEN4-59](qwen4-59.md) | Does a verify row pay for the new experts that its place brings? | Open | Qwen4-35B-A3B UD-IQ4_XS, recorded routes, times modeled from the measured verify pass |
| [QWEN4-61](qwen4-61.md) | Do better odds for the draft's candidates keep more guesses? | Open | Qwen4-35B-A3B UD-IQ4_XS with DFlash2, recorded replies |
| [QWEN4-93](qwen4-93.md) | Can Qwen4 stay within 1 GB of Splash's memory without a loss of speed? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS with DFlash2 on Apple M5 Pro, 82 to 32,033 tokens |
| [QWEN4-92](qwen4-92.md) | Does a cheap form of the model's own block pay as a second opinion? | Rejected | Qwen4-35B-A3B UD-IQ4_XS with DFlash2, recorded replies and Apple M5 Pro |
| [QWEN4-96](qwen4-96.md) | Which of the forms that are still off make a Qwen4 reply faster? | Confirmed | Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows, up to 129,000 tokens |
| [MEM-01](mem-01.md) | Can the token table leave the GPU's wired memory without a loss of speed? | Confirmed | Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro |
| [MEM-02](mem-02.md) | Can a prompt work in the unused end of the K/V caches, with the same bits and time? | Confirmed | Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro |
| [MEM-03](mem-03.md) | Can a prompt too long for the free end of the caches run in stretches that fit? | Confirmed | Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro |

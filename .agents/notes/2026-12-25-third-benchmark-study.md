# Measure Qwen3.5 beside llama.cpp on the steady testbed

The GPU clock of the test Mac falls under sustained work, so the earlier Qwen3.5 speed figures depended on what ran before. The maintainer asked for the whole set again, with the current version and llama.cpp only ([#210](https://github.com/ddonofrio/lwie/issues/210)).

The [new study](../../benchmarks/results/omnicoder-m5-pro-v4/README.md) kept the inputs and points of the first one. Both engines run in every case of both rounds, with the starting arm rotated and the second round reversed. A [measuring rule](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/conditions.py) prepares, records and judges each process, and a refused process repeats its case in the same order. The report shows the refused values beside the accepted ones. The rule is the steady testbed, [steady.py](../../benchmarks/tools/steady.py), in the form that its author handed over for this run. The run can stop between processes and continue. The report gained a side by side table and the distance between rounds, and lost every comparison with values of another day.

The first try on the Mac stopped at the check of the prediction head, which read the published engines as a list. A test now runs that check with the published digests. The first pilot then stopped because it asked the stock adapter for a Metal allocation that it does not record. A test now runs the whole pilot with rows of both adapters.

The study tests passed on Linux, and the rehearsal produced the report, the figures and the README section from synthetic values. Both rounds then ran on the Mac on 26 December: 166 processes, none refused. The evidence leaves out the names of the other programs that ran on that Mac.

The replay of the v0.0.1 packages stopped at a summary whose numbers were equal, because it also compared the digests of the tools. It now compares the values apart from those digests. The README command of the second study stops, because its report and charts are gone.

The [report](../../benchmarks/results/omnicoder-m5-pro-v4/report.md) followed the same day, and its review narrowed what the text claims. The README links it without charts, because the maintainer had withdrawn them. [STOCK-03](../investigations/stock-03.md) follows it.

The maintainer found charts that misled. The parallel driver verified the drafts of one LWIE request at a time, while the engine has a loop that puts every request in the same pass. The [new driver](../../benchmarks/results/omnicoder-m5-pro-v4/parallel/install.py) uses that loop, and [joint.py](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/joint.py) measures it beside one llama.cpp process.
The memory efficiency charts are gone: they divided by the resident memory, which leaves out most of what LWIE holds on the GPU. The conversation now counts its drafts over the 770 tokens that both engines share, so its point is no longer missing.
The report now opens with the charts and leaves out the paragraphs around them. [memory.py](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/memory.py) reads the wired memory of the whole Mac, the same measure for both engines.
The scalability charts show completed requests per hour beside the generation rate.
The report draws the memory of every arm at 10K and 50K once its records arrive.
The first round of the joint passes is in the report. Its points carry one round and say so.
The table with MTP on also lists the prose and conversation prompts, where LWIE generates prose more slowly than stock.
The legends name the draft policy, and the acceptance chart uses bars because its texts have no order.
Joint processes that broke a rule are listed with the values left out.
Both rounds of the joint passes are in the report.
The table compares the conversation nowhere, because the two texts part at token 770.
The memory of both engines is measured and drawn.
memory.py takes a second round in the reverse order.
Review of 26 December: level points, joint session, draft policies and the joint rows of the machine table.
The memory figures now hold two rounds in opposite orders.

# Compare LWIE with Splash on Qwen4

This protocol decides whether the first version meets its goal: faster than Splash on the maintainer's Mac mini, with 98% fidelity and inside the memory ceiling. It comes from [issue #95](https://github.com/ddonofrio/lwie/issues/95) and repeats the [Splash baseline](results/qwen4-splash-baseline/README.md) with both engines in one session. The investigation is [QWEN4-47](../.agents/investigations/qwen4-47.md). A first series ran on 26 and 27 December 2026 ([its report](results/qwen4-m5-pro/report.md)).

## The plan

[plan.json](results/qwen4-m5-pro/plan.json) holds the series as data. [versus.py](tools/versus.py) runs it with the client and the sampler of the baseline, [splash.py](tools/splash.py).

| Stage | Processes, one after another | Visits in each |
| --- | --- | --- |
| `main` | Splash, LWIE, LWIE, Splash, four times | 8 to each of the four short prompts in series L and in series G |
| `depth` | The order of `main` | One after 64, 256, 1,024, 4,000, 32,000, 100,000 and 129,000 tokens, with a second one at the four shortest and `code` in series G before each round |
| `start` | Twelve trios of Splash, LWIE and LWIE with the file of expert uses, in every order twice | One to each short prompt in series L, without a warm-up |
| `repeat` | Eight trios of Splash, Splash with `--verify-rows all` and LWIE, in changing order | Two to each of the three requests of [`edits.json`](results/qwen4-m5-pro/edits.json), in series E and in series EG |
| `shipped` | Six pairs of LWIE as compared and LWIE with its default settings, in alternating order | One after 4,000, 32,000, 100,000 and 129,000 tokens, with `code` before each, all with a fixed seed |

That gives 64 visits to each short prompt and series, 16 at each length of `depth` up to 4,000 tokens and eight at each longer one, in each engine.

**The four long lengths cover what LWIE does differently.** Past 2,051 tokens each row attends to 512 chosen blocks, so 4,000 tokens show that step while the choice is still small. At 32,000 and 100,000 the choice reads more. 129,000 tokens and their reply reach the last of the 32 extents of keys and values, where the expert store is smallest and the memory ceiling is tested. The context of both engines holds 131,072 tokens. No prose is measured at length.

**Every visit of `depth` reads a new text.** An engine that has read a text before finds its n-gram rows in memory and was 100 to 200 ms faster at 4,000 tokens ([issue #201](https://github.com/ddonofrio/lwie/issues/201)). So [new_texts.py](tools/new_texts.py) cuts one text for each visit from the Rust source of the crates on this Mac, and Splash counts its tokens. The two engines of a pair read different texts: both read the model through the same file cache of macOS, so the second one could find the rows of a shared text in memory. A pair shares its place in the order and the length, to three tokens. The texts are made once, while the first Splash runs, and stay in `new-texts.json` in `OUT`. `shipped` keeps the one code cut at four places.

**`repeat` stands apart from the main figure.** Its three requests give a text and ask for it again with a small change: a file of code, a longer one and prose. Reasoning is off, E has temperature 1.0, top-p 0.95, top-k 20, and EG has temperature 0. Most of such a reply is a copy, so an engine can take its guesses from the request. Splash does that in every request that a grammar or the end of a thinking budget does not bind (`runtime/model/Runtime.cpp:3041-3103` at `4250b866`). No option turns it off. How many copied tokens it checks follows from the rows of a cycle, which the launch leaves at `auto`. `--verify-rows all` always takes the most, so Splash runs both ways, and the report says which is faster for it. The runner starts the second one from a copy of `serve.sh` in `OUT`, and changes nothing in the folder of Splash. LWIE copies too once issue [#122](https://github.com/ddonofrio/lwie/issues/122) is in the served module, and the report says whether LWIE named copied tokens. No figure of this stage enters the acceptance or another table, because most requests do not repeat their text.

**`shipped` measures what users get.** The other stages load LWIE with `prefix_snapshots=0`, and the default keeps copies in the place of up to 117 experts. Both loads make the same requests at temperature 0 with one seed. For a served request with a seed no choice of rows reads the clock, so LWIE should repeat the reply whatever its store holds, and the difference is one of time and not of text. Without that mode it does not hold: in the runs of issue #131, which had a seed but let the clock choose, seven of eight replies changed with the store. So the assumption is checked: the report counts the pairs whose replies are equal. For the others it names the first pass whose size differs, because a token can change with the size of its pass. It also counts the visits that found cached prompt tokens, which should be none. The long prompts begin alike, so a short prompt between them keeps the default from reusing one for the next. If the default costs speed at a length, the copies belong only where they pay. This stage does not show what they gain on a second turn. A seeded reply also keeps to the start costs of the loop, so its rate is not comparable with the other stages. No spread of such replies is known yet. By the measurements of issue [#53](https://github.com/ddonofrio/lwie/issues/53) in Splash, 117 experts are worth about 0.6% on code, an estimate that six pairs may not resolve, so the report also gives the slots and the experts read.

**Eight visits, because three show little.** The baseline's three visits for each length span 3.3 to 6.7 tokens/s. With three pairs of processes the interval of a difference would reach about 7 to 14 tokens/s to each side, and with eight about 2 to 5. This is an estimate from that spread.

**No time counts unless the Mac was steady.** Under sustained work the GPU gets hot and its clock falls, while the automatic fan climbs too slowly. In a session of 25 December 2026 this made LWIE read 32,000 tokens in 12.6 s after three minutes of rest and in 14.96 s right after Splash. With the fan held at its maximum, 14 such prompts back to back differed by 0.4%. So [steady.py](tools/steady.py) holds the fan at its maximum during the whole run, for Splash as for LWIE, waits before each process until the GPU has cooled, and records the clock, the temperature and the power of every visit. A visit whose mean clock is under 99% of the highest, or whose GPU passed 99 °C, is kept in `verdicts.jsonl`, does not count, and is made again, three times at most. In a stage where the first reply of a process is the figure, the whole process is made again. In `main` such a visit follows the same prompt again and not the one before it in the round, in both engines alike. An engine that loads the GPU more also lowers the clock more, so the rule could favor it by leaving out its slow visits. The report therefore gives the refused visits by engine and request, and compares those requests with and without them. It gives the clock beside the times.

**The first long visit of a process does not count.** At a steady clock it still took 4% to 10% longer than the next in Splash at 32,000 tokens, and changed by up to 2% in LWIE. So each process of `depth` warms up with a text of 32,000 tokens. The report gives that visit in a table of its own, because it is what a user gets on the first long prompt after a load. It is not made again if the Mac was not steady. In the other stages both arms make every visit at the same place of a process.

**Each arm still starts behind each other one as often.** Before a stage the runner runs a process whose visits do not count, if another arm than `behind` ran last, and a run that continues begins the same way. In `main` and `depth` both processes of a pair then start after the same engine. A process that is made again gets its planned predecessor first, as a discarded one. The report lists what each process started after.

**Each process is paired with its neighbor of the other engine.** The order gives eight pairs, and the interval of a difference follows the differences of the pairs. A slow drift of the machine moves both processes of a pair and hardly the difference.

**A prompt of series L gets more visits if its interval is still too wide.** After `main`, the runner takes half the width of the 95% interval of the difference in tokens/s. Over the limit of the prompt, it adds a block of eight processes, four of each engine, with 32 more visits to that prompt in each. It looks again after every block and stops after four, so a prompt has 64 to 192 visits. The limits are in the plan before the series begins and do not change after.

| Prompt | Smallest lead to show, tokens/s | Limit for half the interval |
| --- | --- | --- |
| `code`, `prose`, `prose-new` | 4 | 2.5 |
| `code-new` | 6, because its visits differ about 2.6 to 5 times as much | 3.5 |

The rule reads the width alone and never which engine is ahead. Each decision is written to `extension.jsonl` before its visits, and the report gives the visits of every prompt with the reason. An added visit follows the same G visit as in `main`, which is kept and not counted.

The rule was tried on the baseline's visits, in 400 drawn sessions for each case, with an assumed drift of 0.7 and of 1.5 tokens/s between processes and a trend of −0.5 for each process. The smallest lead was shown in 95% to 100% of the sessions on every prompt. Two equal engines were told apart in at most 2%. A lead under the smallest can be real and stay unseen, and the version then misses the goal.

A reply has 1,024 tokens. Every process starts with a warm-up visit, which is kept and not counted. Series L uses the launch defaults, G sets temperature 0, and D is G after a long prompt.

**`start` gives a second figure for LWIE, which decides nothing.** LWIE can keep a small file with the experts that earlier replies used and fill its store by it when it loads ([issue #131](https://github.com/ddonofrio/lwie/issues/131)). Splash has nothing like it, so the main figure, which decides the acceptance, never reads or writes one.

- **Where it can show.** The file only matters until a process has made some replies of its own, and the warm-up of `main` would hide most of it. So every process of `start` is new and its first reply counts. The three processes of a trio begin with the same prompt, and the report gives the first reply, the mean of the first four, the time to load and the experts read.
- **What the file has seen.** The four long sessions of [issue #49](https://github.com/ddonofrio/lwie/issues/49), which answer other prompts. They are of the same two kinds, code and prose, and the report says so. The texts of issue #43 stay out, because they answer the measured prompts. The plan names the four by a digest of their first 4,000 tokens, and any other text is refused.
- **What keeps the two apart.** LWIE keeps a file by default, so the main figure is always loaded with `expert_uses` set to `off`. The stage `shipped` leaves the default, in a folder of its own for each process, so none starts with a file. After every load the runner asks LWIE which file it uses and stops if it is not the expected one, also if LWIE chose one by itself. The file names its model, and LWIE starts empty from a file that it cannot use, with a line in its log. The runner stops at that line, and also if LWIE reports that the file named no expert. Each process of the second figure gets its own copy of the frozen file, whose digest is checked first, so no measured reply reaches a later process.
- **How exact it is.** From the spread of the baseline's visits, twelve trios show a gain of about 9 tokens/s in the first reply and 4.5 in the mean of four, four times in five. This is an estimate. The file may gain less: the count in issue #131 saves about 900 reads in 256 tokens, some 0.4 s of a reply of 9 s. The report therefore also gives the time to the first eighth of the text and the experts missing for the first 128 tokens, where the effect sits.
- **The load holds the fill.** LWIE fills its store before it takes requests, so `Load` includes it. Whether Splash has filled its own when it first answers is not checked.
- **`off` hides one cost.** The engine counts the uses in every case, also without a file, so `off` leaves out only the write, which comes after the last token. Issue [#131](https://github.com/ddonofrio/lwie/issues/131) measured it on eight replies: 0.33 to 0.63 ms, and 5.2 ms once. The five replies with the same text took the same time with and without it, within 0.3%. A reply takes about nine seconds, so the main figure can use `off`.

**Time on the Mac, an estimate: about eight hours, and about six without added visits.** The waits until the GPU has cooled come on top and are not known yet. It comes from the times of single visits and loads in the trial of 25 December 2026, which count for nothing else. `main` takes about 2 hours and 50 minutes, `depth` 1 hour and 15 minutes, `start` 10 minutes, `repeat` 26, `shipped` 1 hour, and the six fidelity dumps about 25 minutes, which the trial did not run. Reading the prompts of 100,000 and 129,000 tokens is most of `depth` and `shipped`. A block takes about 20 minutes for each of its prompts, and the simulation needs about two hours of them, most on `code` and `code-new`. With all four prompts at the limit the whole takes about eleven and a half hours.

## The short plan, with the default settings

[This plan](results/qwen4-beside-splash-v2/plan.json) compares a build as a user gets it, in about 90 minutes on the Mac, an estimate from the 65 minutes of [the plan before](results/qwen4-beside-splash/plan.json), which had half the long prompts. [run.sh](results/qwen4-beside-splash-v2/run.sh) has every step. The plan gives every chart of the report and no more. Each stage has the processes Splash, LWIE, LWIE, Splash, Splash, LWIE, LWIE, Splash.

| Stage | Visits in each process | Replies for each point and engine |
| --- | --- | --- |
| `depth` | Two rounds of a new text of each length, from 64 to 129,000 tokens, with a second turn after 4,000 and 32,000 | 8, each the first reply after a prompt that is read whole |
| `main` | Two to each short prompt in series L and in series G | 8 |
| `repeat` | Two to each text to rewrite in series E and in series EG | 8 |

- **`"defaults": true` loads LWIE without a setting but the place of its draft**, and the runner refuses another `--set`. The build has to keep a copy of a prompt's state by default ([issue #238](https://github.com/ddonofrio/lwie/issues/238)), and the report gives the number that the service answers. Each process has a folder of its own, so it starts without a file of expert uses. The HTTP service names no cycles and no seeds, so the visits have none.
- **Series T is the second turn.** It sends the first request again with the engine's own reply and one more question, and asks for 256 tokens. Both engines can start from what they kept, and the report gives the tokens that each found. If the Mac was not steady, a new first turn comes before the new second one. That first turn does not count.
- **No whole prompt starts from a cache.** LWIE keeps the end of the last prompt, and Splash gets a new `cache_salt` each time. So no prompt of 256 tokens or more comes twice in a row, and `code` comes between if one is made again. If a visit of a series other than T still finds cached tokens in either engine, the run stops.
- **[turns.json](results/qwen4-beside-splash/turns.json) repeats the second turns alone**, in both engines and as many processes. `report --turns RUN` puts them in the place of those of the series, which stay in a table. `--turns-about` names the text beside them, which says why they were repeated.
- **The whole request is timed for the same tokens.** If the reply to a new text ends before 1,024 tokens, its time is computed: the first token, and the rest at the measured rate. An asterisk marks such a point.
- **`versus cycles OUT` counts what LWIE does for each request**, after the series: cycles, experts read and expert slots. One more process for each stage makes the requests in the order of a timed one, warm-up included, because the experts read depend on what came before. It leaves out the second turns and reads 100,000 and 129,000 tokens once. It asks through the control socket of the same service, whose answer has the engine's own counts. Nothing in it is timed. The report divides the tokens of a cycle by the measured rate for the time of a cycle. Splash's cycles come from its timed visits.
- **New and repeated text stand apart after long prompts.** At temperature 0 a reply can repeat itself or its prompt, and a draft guesses such text almost whole. A reply is new text if under half of its runs of 12 words came before, in its request or in itself. The report gives the rate with every reply and with the new texts alone, and `visits.tsv` has the share of each reply in the column `repeated`.
- **Fidelity is scored at the measured commit.** The example `speculate` runs the loop of a served request on the four texts of the reference, and `versus fidelity --passes FILE` reads the reference through the passes that it chose. The report sets their mean rows beside those of the service. The step `long` of `run.sh` scores [12 replies after 32,000 tokens](results/qwen4-long-context/README.md#the-longer-run-at-32000-tokens) too.
- **It decides no acceptance of speed or memory.** Two rounds in four processes show large differences only.

## Checks before a series

The run stops with a reason if one of these does not hold.

- 15 GiB of disk are free before every start. Below about 14.15 GiB Splash turns its SSD cache off and plans a smaller expert store, by its source. It kept its 6,614 slots at 15.98 GiB, the least seen in a run. This mark is right only together with the next check, which refuses any Splash without them.
- Splash's log names 6,614 slots.
- No other `lwied` or `serve-native` runs, and both ports are free. One engine is loaded at a time.
- **Two visits of one prompt are independent.** The first process of each engine makes them before its series. The texts have to differ, no prompt token may come from a cache, and no request carries a seed. LWIE also has to report two different seeds and the passes of both replies. Splash draws a random seed for each request (`docs/api.md:82` at `4250b866`) and does not report it, so its check rests on the texts.

A visit that finds cached prompt tokens later is kept and not counted. `lwied` ignores `cache_salt`, so an LWIE that reuses prefixes has to be loaded with `--set prefix_snapshots=0` ([issue #94](https://github.com/ddonofrio/lwie/issues/94)). By default LWIE keeps up to three copies of its state for a prompt of 256 tokens or more. They take 198 MB, the place of 117 experts, so the long prompts of `depth` have more experts in memory here than by default. The short prompts, which decide the speed goal, are under 256 tokens and make no copy. The stage `shipped` measures the difference.

**LWIE has to run its fast expert step.** While it loads, the engine tries once whether its kernels can wait for the host. If the GPU is busy at that moment, it keeps a slower step until it ends. The runner reads `experts.mechanism` in the status, stops such a load before its first visit and loads again, at most three times in all. The report lists these loads.

**LWIE's visits ask for `lwie_details`**, because the report needs the seed, the cycles and the passes, and Splash gives its counters without being asked. Whether that costs speed has to be checked once on the Mac, before the series. With LWIE loaded as in the series, this alternates visits with and without it, and `summary` prints both:

```sh
PYTHONPATH=benchmarks python3 -B -m tools.splash run details.jsonl --prompts prompts.json --process details --base http://127.0.0.1:PORT --pid PID \
  --cells L:prose,G:prose --rounds 16 --details alternate
PYTHONPATH=benchmarks python3 -B -m tools.splash summary details.jsonl
```

## Run it

The programs need Python 3.11 or newer with [the pinned packages](requirements.txt), so activate that environment first. The `python3` of macOS is too old.

First make the file of expert uses, once. `RECORDS` are the folders of the routes that issue #49 recorded. Pass them as `code-1 prose-1 code-2 prose-2`, because the order can change the last bits of the file.

```sh
cargo build --release --locked --manifest-path modules/apple-m5-pro/qwen4/compute/Cargo.toml --example expert_store
PYTHONPATH=benchmarks python3 -B -m tools.versus uses expert-uses --plan benchmarks/results/qwen4-m5-pro/plan.json \
  --program modules/apple-m5-pro/qwen4/compute/target/release/examples/expert_store --model MODEL --records RECORDS
```

The baseline's prompts have 32,000 and 100,000 tokens. Add the other two lengths once, with Splash running, from the same folder, `modules/apple-m5-pro/qwen3.5/compute/src`. Its files on main at 0.17.0-alpha still give the text of both. The command changes no prompt that exists, and stops if the source is another one.

```sh
PYTHONPATH=benchmarks python3 -B -m tools.splash prompts prompts.json --keep BASELINE-PROMPTS.json --lengths 4000 129000 \
  --source modules/apple-m5-pro/qwen3.5/compute/src
```

Stop every other engine and leave the machine idle. The runner sets the fan and reads the sensors, so `sudo -n` has to work. `DRAFT` is the folder of incoai's DFlash2. Without it LWIE looks for `dflash2` beside the model, and loads without a draft if there is none, so the runner stops then. A build without the Qwen4 profile inside also needs `--profiles` with a folder that holds `profiles/qwen4-35b-a3b.json` alone. A build that has it refuses a second one. `SPLASH` is the folder of `serve.sh`, `OUT` a new folder outside the repository, and `prompts.json` the prompts with the four lengths.

```sh
./scripts/build
cargo build --release --locked -p lwie-module-qwen4
PYTHONPATH=benchmarks python3 -B -m tools.versus run $OUT --plan benchmarks/results/qwen4-m5-pro/plan.json --prompts prompts.json benchmarks/results/qwen4-m5-pro/edits.json \
  --splash $SPLASH --lwied target/release/lwied --module target/release/liblwie_module_qwen4.dylib --model MODEL-00001-of-00002.gguf \
  --set prefix_snapshots=0 --set draft=DRAFT --uses expert-uses
```

**Try it first.** `trial.json` in place of `plan.json`, with an `OUT` of its own, makes one or two visits of each stage in nine processes. It takes about seven minutes and finds faults. No figure of it counts.

**Prompts by length alone.** `--stages depth` with the same plan and an `OUT` of its own measures the first token and the speed of a reply at seven lengths. It takes about 75 minutes.

`--stages main`, or another name, runs a part. Only `start` needs `--uses`. The same command continues a run that stopped: a complete process is not repeated, and an incomplete one starts again under a new name, with its visits kept and not counted. A file `stop` in `OUT` ends the run after the process that runs. `--set KEY=VALUE` gives LWIE a load setting. The program stops only the engines that it started.

## Score the fidelity

A row's arithmetic depends on the size of its pass, so the reference texts go through the passes that LWIE chose while it made the L visits. `REFERENCE` is the dump of [the fidelity protocol](qwen4-fidelity.md).

```sh
cargo build --release --locked --manifest-path modules/apple-m5-pro/qwen4/compute/Cargo.toml --example plain_step
PYTHONPATH=benchmarks python3 -B -m tools.versus fidelity $OUT --reference REFERENCE --own benchmarks/results/qwen4-splash-baseline/reference/own.json \
  --program modules/apple-m5-pro/qwen4/compute/target/release/examples/plain_step --model MODEL-00001-of-00002.gguf
```

It makes six dumps of about 4 GB, one at a time, compares each and deletes it: four replays with the passes of other visits, plain steps, and the prompt pass. The prompt pass needs `score --chunks` of [issue #91](https://github.com/ddonofrio/lwie/issues/91). Each replay takes one reply from another process for each text, because a reply is as long as a text.

## Write the report

```sh
PYTHONPATH=benchmarks python3 -B -m tools.versus report $OUT --plan benchmarks/results/qwen4-m5-pro/plan.json \
  --bets benchmarks/results/qwen4-m5-pro/bets.json --to benchmarks/results/qwen4-m5-pro \
  --title "LWIE and Splash on Qwen4-35B-A3B" --about benchmarks/results/qwen4-m5-pro/about.md
```

[The program](tools/versus_report.py) writes `README.md` with all tables, `visits.tsv`, which has a line for every visit with its seed, and `report.md` with [the charts](tools/versus_charts.py). `--about` names the text that opens both: the commits measured, and each rule that is not met. It also writes `processes.jsonl` without the names of the Mac's programs and folders. The raw records have them, so do not publish those. It returns 0 if the version passes, 1 if it fails and 2 if something is not measured.

**The charts keep the measures apart.** Generation, first token, whole request and memory have charts of their own. A chart is drawn only if every engine has the same number of visits at each of its points, in at least two processes. The report names each point that is missing. It calls a point level if the medians of the processes of both engines overlap, and lists the points where Splash is ahead in a section of their own. If one of them is measured again, every point of its stage is, in both engines, and the report gives both series. To repeat only the lost points until they win would choose by the result. Memory is read in two ways, both alike for the two engines: the peak footprint of the process, which the ceiling uses, and the peak of the wired memory of the whole Mac above what was wired before the process started. The second is read once a second, so a shorter peak can be missed, and what the rest of the Mac wires meanwhile counts as the engine's. Both limits are the same for the two engines.

| Goal | Rule |
| --- | --- |
| Speed | In series L, the difference between the medians of LWIE and Splash is above zero on each of the four prompts, with its whole 95% interval, over all planned and added visits. It is not decided while a block is missing |
| Fidelity | Every replay and the prompt pass reach the mark of [the fidelity protocol](qwen4-fidelity.md#the-rule). Plain steps are reported and decide nothing |
| Memory | The highest footprint of any LWIE visit is under 20.03 GB at every length, and swap never exceeds its value before the process started |

**The interval of a difference** covers two: a bootstrap over processes and then visits, and Student's t over the medians of the processes. Both follow the pairs. Where processes have no neighbor, as in the dry run, they take each engine apart, with the degrees of freedom of one engine. The baseline took the wider of the two for a single median. A figure outside the acceptance is read the same way. If zero lies inside the interval the report says "no difference shown", also where the medians favor LWIE.

[bets.json](results/qwen4-m5-pro/bets.json) lists the bets of [issue #54](https://github.com/ddonofrio/lwie/issues/54). To record a result, replace `"measured": null` with `result`, `runs`, `spread` and `evidence`, and set `default`. A bet without them prints as "not measured".

## Try it without the engines

[The stand-ins](tests/stub_engines.py) answer like both servers on any machine, and [the tests](tests/test_versus.py) run the whole path with them. The dry run makes every visit of LWIE's side to a stand-in that generates 95 tokens/s, and takes recorded visits of Splash as the other side.

```sh
PYTHONPATH=benchmarks python3 -B -m tests.stub_engines OUT --splash-visits main.jsonl depth.jsonl
```

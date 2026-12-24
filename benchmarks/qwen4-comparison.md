# Compare LWIE with Splash on Qwen4

This protocol decides whether the first version meets its goal: faster than Splash on the maintainer's Mac mini, with 98% fidelity and inside the memory ceiling. It comes from [issue #95](https://github.com/ddonofrio/lwie/issues/95) and repeats the [Splash baseline](results/qwen4-splash-baseline/README.md) with both engines in one session. The investigation is [QWEN4-47](../.agents/investigations/qwen4-47.md). **No engine has run under it yet.**

## The plan

[plan.json](results/qwen4-m5-pro/plan.json) holds the series as data. [versus.py](tools/versus.py) runs it with the client and the sampler of the baseline, [splash.py](tools/splash.py).

| Stage | Processes, one after another | Visits in each |
| --- | --- | --- |
| `main` | Splash, LWIE, LWIE, Splash, LWIE, Splash, Splash, LWIE | 16 to each of the four short prompts in series L and in series G |
| `depth` | Splash, LWIE, LWIE, Splash, Splash, LWIE | One to `code` in series G, one after 32,000 tokens and one after 100,000 |

That gives 64 visits to each short prompt and series, and three to each long prompt, in each engine.

**A prompt of series L gets more visits if its interval is still too wide.** After `main`, the runner takes half the width of the 95% interval of the difference in tokens/s. Over 4 tokens/s, it adds a block of four processes, two of each engine, with 32 more visits to that prompt in each. It looks again after a block and stops after two, so a prompt has 64, 96 or 128 visits. The rule and its limit are in the plan before the series begins. It reads the width alone and never which engine is ahead, each decision is written to `extension.jsonl` before its visits, and the report gives the visits of every prompt with the reason. An added visit follows the same G visit as in `main`, which is kept and not counted.

The rule was tried on the baseline's visits to `code-new`, in 400 drawn sessions for each case, with an assumed drift of 1.5 tokens/s between processes. A true gain of 6 tokens/s was shown in 93% of them, against 59% with 64 visits. Two equal engines were told apart in 1% to 2.5%, below the 5% that the interval allows.

A reply has 1,024 tokens. Every process starts with a warm-up visit, which is kept and not counted. Series L uses the launch defaults, G sets temperature 0, and D is G after a long prompt.

**Time on the Mac, an estimate: about four and a quarter hours.** The baseline's 512 short visits took about 1 hour and 40 minutes with reloads, so `main` takes about 3 hours and 20 minutes at Splash's speed in both engines. `depth` takes about 30 minutes and the six fidelity dumps about 25. Each added block takes about 25 minutes for one prompt, so `code-new` can add up to 50, and all four prompts at the limit 3 hours and 20 minutes. A slower LWIE adds its share.

## Checks before a series

The run stops with a reason if one of these does not hold.

- 16 GiB of disk are free before every start. With less, Splash turns its SSD cache off and plans a smaller expert store.
- Splash's log names 6,614 slots.
- No other `lwied` or `serve-native` runs, and both ports are free. One engine is loaded at a time.
- **Two visits of one prompt are independent.** The first process of each engine makes them before its series. The texts have to differ, no prompt token may come from a cache, and no request carries a seed. LWIE also has to report two different seeds and the passes of both replies. Splash draws a random seed for each request (`docs/api.md:82` at `4250b866`) and does not report it, so its check rests on the texts.

A visit that finds cached prompt tokens later is kept and not counted. `lwied` ignores `cache_salt`, so an LWIE that reuses prefixes has to be loaded with `--set prefix_snapshots=0` ([issue #94](https://github.com/ddonofrio/lwie/issues/94)).

## Run it

Stop every other engine and leave the machine idle. `SPLASH` is the folder of `serve.sh`, `OUT` a new folder outside the repository, and `prompts.json` the frozen prompts of the baseline.

```sh
./scripts/build
cargo build --release --locked -p lwie-module-qwen4
PYTHONPATH=benchmarks python3 -B -m tools.versus run $OUT --plan benchmarks/results/qwen4-m5-pro/plan.json --prompts prompts.json \
  --splash $SPLASH --lwied target/release/lwied --module target/release/liblwie_module_qwen4.dylib --profiles profiles --model MODEL-00001-of-00002.gguf
```

`--stages main` or `--stages depth` runs a part. The same command continues a run that stopped: a complete process is not repeated, and an incomplete one starts again under a new name, with its visits kept and not counted. `--set KEY=VALUE` gives LWIE a load setting. The program stops only the engines that it started.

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
  --bets benchmarks/results/qwen4-m5-pro/bets.json --to benchmarks/results/qwen4-m5-pro
```

[The program](tools/versus_report.py) writes `README.md` and `visits.tsv`, which has a line for every visit with its seed. It returns 0 if the version passes, 1 if it fails and 2 if something is not measured.

| Goal | Rule |
| --- | --- |
| Speed | In series L, the difference between the medians of LWIE and Splash is above zero on each of the four prompts, with its whole 95% interval, over all planned and added visits. It is not decided while a block is missing |
| Fidelity | Every replay and the prompt pass reach the mark of [the fidelity protocol](qwen4-fidelity.md#the-rule). Plain steps are reported and decide nothing |
| Memory | The highest footprint of any LWIE visit is under 20.03 GB at every length, and swap never exceeds its value before the process started |

**The interval of a difference** covers two: a bootstrap over processes and then visits, and Student's t over the medians of the processes, with the degrees of freedom of one engine. The baseline took the wider of the two for a single median. A figure outside the acceptance is read the same way. If zero lies inside the interval the report says "no difference shown", also where the medians favor LWIE.

[bets.json](results/qwen4-m5-pro/bets.json) lists the bets of [issue #54](https://github.com/ddonofrio/lwie/issues/54). To record a result, replace `"measured": null` with `result`, `runs`, `spread` and `evidence`, and set `default`. A bet without them prints as "not measured".

## Try it without the engines

[The stand-ins](tests/stub_engines.py) answer like both servers on any machine, and [the tests](tests/test_versus.py) run the whole path with them. The dry run makes every visit of LWIE's side to a stand-in that generates 95 tokens/s, and takes recorded visits of Splash as the other side.

```sh
PYTHONPATH=benchmarks python3 -B -m tests.stub_engines OUT --splash-visits main.jsonl depth.jsonl
```

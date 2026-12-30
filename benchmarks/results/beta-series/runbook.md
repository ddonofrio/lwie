# Run the two series of the beta

[Return to the index](README.md)

About 8 hours on the Mac mini: Qwen3.5 beside llama.cpp takes about 6 ([#283](https://github.com/ddonofrio/lwie/issues/283)) and Qwen4 beside Splash about 2 ([#95](https://github.com/ddonofrio/lwie/issues/95)). Both times are estimates.

## Rules

- **One job on the Mac at a time.** No build, test, agent or other measurement runs beside a series. Not every tool takes the lock `/private/tmp/lwie-native-501.lock`, so look at the process list too.
- **Both series measure the same frozen commit**, built after the freeze. A merge after it starts both again.
- **LWIE loses at no point.** Level counts as not losing: the ranges of the two engines meet. Memory may be up to 1 GB above the other engine ([#290](https://github.com/ddonofrio/lwie/issues/290)).
- A process that the [testbed](../../steady.md) refuses runs again and stays in the report.
- Swap must not grow during the requests of LWIE. The load may move memory of other programs ([#236](https://github.com/ddonofrio/lwie/issues/236)).
- Never set `LWIE_` variables or `ANTHROPIC_BASE_URL` in the shell of a series.
- `lwie` on the `PATH` of this Mac is an old build of `~/code/guess/lwie`. Name every program by its whole path.

## Before

1. The [checklist](checklist.md) has no open row but those that it names as decided, and #305 has passed.
2. `pgrep -fl 'lwied|splash|llama|battery|versus|steady|cargo'` shows nothing.
3. 20 GB of disk are free: the Qwen4 series asks for 16 GiB at its start, and the records of the Qwen3.5 one come before it.
4. High Power is on, the Mac is on mains power, and `sudo -n true` works.

## 1. Freeze and build

```sh
export REPO=$HOME/code/lwie TOOLS=$HOME/lwie-beta-series-tools
git -C "$REPO" fetch origin main claude/project-thread-9rr010
export FROZEN=$(git -C "$REPO" rev-parse origin/main)
git -C "$REPO" worktree add --detach "$TOOLS" origin/claude/project-thread-9rr010
alone() { lockf -kt 0 "/private/tmp/lwie-native-$UID.lock" /usr/bin/caffeinate -i "$@"; }
```

Write `$FROZEN` in #290 and in both reports.

The fan helper accepts only the exact `lwied` that it was installed for. **Install it again after every build:**

```sh
BUILD=$REPO/target/release      # the folder of the build
sudo "$BUILD/lwie-fan" install "$BUILD/lwied"
"$BUILD/lwie-fan" read
```

During a series the testbed holds the fan for both engines. The Qwen4 series points its service at no helper, because the helper would give the fan back when the service stops, and the Qwen3.5 series runs without the service. Before a series, wait two minutes after the last request of any other `lwied` and stop it.

## 2. Qwen4 beside Splash

It goes first: it is the shorter one, and a fault in the frozen commit shows sooner. [The steps](../qwen4-beside-splash-v2/run.sh) need a worktree at `WORK`, `$HOME/lwie-versus-next` by default, which they move to the commit.

```sh
run=$TOOLS/benchmarks/results/qwen4-beside-splash-v2/run.sh
export OUT=$HOME/lwie-versus-beta      # a new folder for a new commit
alone "$run" check
alone "$run" build "$FROZEN"
cat "$OUT/bin/tree"                    # the frozen commit
alone "$run" first                     # look at both processes before the rest
alone "$run" series                    # the same command goes on after a stop
alone "$run" cycles
alone "$run" fidelity
alone "$run" long
alone "$run" pack
```

`touch "$OUT/run/stop"` ends it after a process. Remove the file to go on.

## 3. Qwen3.5 beside llama.cpp

[Its guide](../omnicoder-m5-pro-v5/reproduce.md) has the details. `MODEL` is OmniCoder-9B Q8_0 and `HEADFILE` its standalone prediction head. `BATTERY` is a new folder on their volume, and no `WORK`, which names the worktree of the other series. It is outside of the home folders. The stock llama.cpp `7b923e60` has to be at the paths of the published manifests.

```sh
cd "$TOOLS"
export BENCHPY=/private/var/tmp/lwie-beta-venv/bin/python   # NumPy, Matplotlib and jsonschema
export PROTO=$TOOLS/benchmarks/results/omnicoder-m5-pro-v5/protocol
export BATTERY=/private/var/tmp/lwie-beta-$(date +%m%d)
"$BENCHPY" -B -m unittest discover -s "$PROTO"
alone "$BENCHPY" -B "$PROTO/battery.py" "$BATTERY" build --revision "$FROZEN" --model "$MODEL" --head "$HEADFILE"
alone "$BENCHPY" -B "$PROTO/battery.py" "$BATTERY" pilot
alone "$BENCHPY" -B "$PROTO/battery.py" "$BATTERY" measure
```

`touch "$BATTERY/stop"` ends it before the next process, and the same command goes on. A reply of code that differs from the stock one stops it: that is a fault of the engine, not of the run.

## 4. While they run

- Look after the first process of each engine, then rarely. Reading a log is light. Building or loading a model is not.
- A series ends with `DONE` or `== series ended`. Anything else is a stop: read the last lines and the refused runs, and start the same command again.

## 5. After

1. Write both reports: `publish.py` of [the Qwen3.5 study](../omnicoder-m5-pro-v5/reproduce.md#publish-and-rebuild-offline), and `versus report` as [the method of the comparison](../../qwen4-comparison.md) shows.
2. List every point where LWIE is behind, and every level one. **A point behind:** the maintainer gets the list, the cause is fixed, and the series runs again on the new commit.
3. No point behind: commit the reports and the README sections to the pull request of the tools, close the issues of [the checklist](checklist.md#close-with-the-series-and-do-not-stop-it), and point the install guides to the tag.
4. The maintainer decides about the tag and its publication.

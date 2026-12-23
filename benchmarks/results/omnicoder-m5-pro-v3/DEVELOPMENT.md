# Maintaining the second study

Follow the [benchmark development guide](../../DEVELOPMENT.md) and the [project workflow](../../../DEVELOPMENT.md).

| File | Purpose |
| --- | --- |
| [study.py](protocol/study.py) | Cases, arms, control points, round order and manifests |
| [build.sh](protocol/build.sh) | Builds of both versions and the model folders |
| [parallel/install.py](parallel/install.py) | The parallel driver for the current version |
| [run.py](protocol/run.py) | Build identity, pilot and resumable execution |
| [analyze.py](protocol/analyze.py) | Join with the published values, control checks, tables and figures |
| [publish.py](protocol/publish.py) | Evidence release, offline replay, report and README section |
| [rehearse.py](protocol/rehearse.py) | Synthetic run of the offline path |

Run the tests after each change, and the rehearsal after a change to the analysis or the text.

```sh
"$BENCHPY" -B -m unittest discover -s "$PROTO"
```

Read the published values through the v0.0.1 checksum list and keep that release unchanged. Freeze the schedule and the control limits before the first measured process. Record a later change as a new experiment. Keep numbers out of handwritten text: the generator takes every value from the summary.

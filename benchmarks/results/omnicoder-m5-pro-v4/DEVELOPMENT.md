# Maintaining the third study

Follow the [benchmark development guide](../../DEVELOPMENT.md) and the [project workflow](../../../DEVELOPMENT.md).

| File | Purpose |
| --- | --- |
| [study.py](protocol/study.py) | Cases, arms, order and manifests |
| [conditions.py](protocol/conditions.py) | The measuring rule: what happens before, during and after each process |
| [build.sh](protocol/build.sh) | Builds of the current version and the model folders |
| [run.py](protocol/run.py) | Build identity, pilot and resumable execution |
| [again.py](protocol/again.py) | One to eight requests again with a later LWIE revision |
| [analyze.py](protocol/analyze.py) | Values, repeatability, tables and figures |
| [publish.py](protocol/publish.py) | Evidence release, offline replay, report and README section |
| [rehearse.py](protocol/rehearse.py) | Synthetic run of the offline path |

The study reads the prompts, reference outputs and parallel shapes of the [first study](../omnicoder-m5-pro-v2/README.md), and the [parallel installer](../omnicoder-m5-pro-v3/parallel/install.py) of the second one. Keep those files unchanged.

Run the tests after each change, and the rehearsal after a change to the analysis or the text.

```sh
"$BENCHPY" -B -m unittest discover -s "$PROTO"
```

Freeze the schedule and the measuring rule before the first measured process. Record a later change as a new experiment. Keep numbers out of handwritten text: the generator takes every value from the summary.

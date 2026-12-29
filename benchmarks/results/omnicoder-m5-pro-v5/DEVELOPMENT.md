# Maintaining the fourth study

Follow the [benchmark development guide](../../DEVELOPMENT.md) and the [project workflow](../../../DEVELOPMENT.md).

| File | Purpose |
| --- | --- |
| [cases.py](protocol/cases.py) | Cases, arms and order |
| [battery.py](protocol/battery.py) | Builds, inputs, pilot and resumable execution on the Mac |
| [results.py](protocol/results.py) | Values, verdicts and tables from the records of the processes |
| [charts.py](protocol/charts.py) | Charts and their CSV files |
| [install.py](parallel/install.py) | The driver of several requests, put into a copy of the measured revision |
| [publish.py](protocol/publish.py) | Public evidence, offline rebuild, report and README section |
| [rehearse.py](protocol/rehearse.py) | A synthetic work folder for the tests |

The study reads the prompts, the stock replies and the driver sources of the [first study](../omnicoder-m5-pro-v2/README.md). Keep those files unchanged.

```sh
"$BENCHPY" -B -m unittest discover -s benchmarks/results/omnicoder-m5-pro-v5/protocol
```

Freeze the schedule and the measuring rule before the first measured process. Keep numbers out of handwritten text.

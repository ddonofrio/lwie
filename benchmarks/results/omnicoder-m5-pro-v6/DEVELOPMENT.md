# Maintaining the fifth study

Follow the [benchmark development guide](../../DEVELOPMENT.md) and the [project workflow](../../../DEVELOPMENT.md).

| File | Purpose |
| --- | --- |
| [cases.py](protocol/cases.py) | Cases, arms, rounds and order |
| [series.py](protocol/series.py) | The device run, with the [runner of the fourth study](../omnicoder-m5-pro-v5/protocol/battery.py) |
| [results.py](protocol/results.py) | Values, verdicts and tables from the records of the processes |
| [charts.py](protocol/charts.py) | Charts and their CSV files |
| [judge.py](protocol/judge.py), [teacher.cpp](protocol/teacher.cpp) | The verdict on each reply that parts |
| [publish.py](protocol/publish.py) | The joined work folder, public evidence, offline rebuild, report and README section |
| [rehearse.py](protocol/rehearse.py) | A synthetic work folder for the tests |

```sh
(cd benchmarks/results/omnicoder-m5-pro-v6/protocol && "$BENCHPY" -B -m unittest)
```

Freeze the schedule and the measuring rule before the first measured process. Keep numbers out of handwritten text.

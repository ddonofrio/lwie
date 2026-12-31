# LWIE beside llama.cpp, oMLX and Splash

This folder joins the three closed comparisons of LWIE on Apple M5 Pro into one report, with the four engines in the same charts. It measures nothing: every value comes from the published data of a study.

- [Report](report.md): the charts of the four engines together, the tables and every chart of the three comparisons
- [Method](method.md): which model each engine ran, where each value comes from and how the three studies measured
- [compare.py](protocol/compare.py): the program that reads the three studies and writes the figures and the report

| Engine | Study |
| --- | --- |
| llama.cpp | [The final version of Qwen3.5 beside llama.cpp](../omnicoder-m5-pro-v6/README.md) |
| oMLX | [OmniCoder in LWIE and oMLX](../omnicoder-omlx-m5-pro/README.md) |
| Splash | [The beta and Splash on Qwen4-35B-A3B](../qwen4-beside-splash-v2/README.md) |

## Rebuild

Install the [benchmark packages](../../requirements.txt). From this folder run

```sh
python -B protocol/compare.py
(cd protocol && python -B -m unittest)
```

The program writes `figures/` and `report.md`. When a study publishes a newer series, name its folder in `SOURCES` of the program and run it again. Keep numbers out of handwritten text: the report is written by the program.

# Name the MTP settings in the charts and the README

## Problem

The maintainer found the label of LWIE with adaptive MTP in the README charts unclear. The legend read "llama.cpp", "LWIE" and "LWIE, default load". It named neither the four drafts of the first two nor the adaptive drafts of the third, and no chart spelled out MTP. In the charts of several requests LWIE also chooses its drafts, and the legend and the tables said only "LWIE · MTP".

## Change

- The [chart program](../../benchmarks/results/omnicoder-m5-pro-v5/protocol/charts.py) and the [report](../../benchmarks/results/omnicoder-m5-pro-v5/report.md) use the names "llama.cpp · MTP, 4 drafts", "LWIE · MTP, 4 drafts" and "LWIE · adaptive MTP". One function in [results.py](../../benchmarks/results/omnicoder-m5-pro-v5/protocol/results.py) gives them, so a new chart inherits them.
- Dashes and pale bars mean adaptive MTP in every chart. Each panel has its own legend.
- The four README charts explain MTP or prefill in a line above the plot. The speedup axis reads "Speed, llama.cpp without MTP = 1".
- The [README](../../README.md), the report and the [method](../../benchmarks/results/omnicoder-m5-pro-v5/method.md) say what adaptive MTP is.
- The README and both methods state that the fan is held at its maximum for LWIE and for the other engine alike.
- The README calls the other speed figures provisional. The two series of the beta are closed.

## Validation

`publish.py reproduce` rebuilt the published evidence before and after the change, and all 22 checksummed data files, the CSV of each chart among them, are byte-identical. The new images were read by eye. Nothing was measured.

## Open

The charts beside Splash keep their labels, which name no MTP setting. Their program draws from the run folder on the Mac.

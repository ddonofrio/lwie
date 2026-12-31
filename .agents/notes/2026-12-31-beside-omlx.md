# Publish the comparison of Qwen3.5 with oMLX

## Problem

The maintainer asked for a comparison with [oMLX](https://github.com/jundot/omlx). A first one showed that oMLX gave its first token sooner at 10,000 tokens. The prompt path changed for it from 0.59.13-beta to 0.59.18-beta ([PREFILL-08](../investigations/prefill-08.md)), and the series ran again with the last of them.

## Change

- [The report](../../benchmarks/results/omnicoder-omlx-m5-pro/report.md) has LWIE 0.59.18-beta beside oMLX 0.8.10.dev1, one request at a time from 10K to 125K tokens, with its data and [method](../../benchmarks/results/omnicoder-omlx-m5-pro/method.md).
- The [README](../../README.md) has two charts for each comparison with it and with Splash. The first token and the rewritten texts of Splash moved from their charts to the text.
- The [Splash report](../../benchmarks/results/qwen4-beside-splash-v2/report.md) says why its values also stand for the later commit.
- oMLX has one value in each cell, the better one of its two memory limits. The method says in prose which requests its default limit did not finish. The maintainer chose this form.

## Validation

159 counted processes, none refused. LWIE leads all 153 comparisons of speed. It uses more memory in 52 of 102 comparisons, most of them on short prompts. The offline rebuild gives the same bytes, and the tests of the protocol run in GitHub's checks.

## Open

The comparison with llama.cpp at the same version is running and comes on its own. [Issue #354](https://github.com/ddonofrio/lwie/issues/354) asks whether the memory of LWIE can grow with the prompt.

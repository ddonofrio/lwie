# Draft for eight requests of Qwen3.5 in passes of sixteen rows

Date: 2026-12-26

With MTP on, eight requests filled the eight rows of a pass with their own tokens and carried no drafts. [Issue #224](https://github.com/ddonofrio/lwie/issues/224) asks for room.

- **A session of eight sequences runs passes of sixteen columns** in the matrix units of [SPEC-03](../investigations/spec-03.md). Sessions with fewer sequences keep the passes they had until they are measured.
- **The head works for all requests at once.** One read of its weights catches every sequence up, and one read makes a draft for each.
- **The plan of a pass adds drafts one by one**, the one worth most first, since eight lanes in sixteen columns have too many plans to weigh.
- **Cost.** About 16 MB more scratch in a session of eight.
- **Validation.** Eight replies of 1,024 tokens equal the reference in both runs, at 235.6 and 235.5 tokens/s against 199.1 for llama.cpp. [SPEC-04](../investigations/spec-04.md) has the runs.

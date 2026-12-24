# PARITY-01 · Explain the conversation divergence at output token 770

**Status.** Inconclusive · **Stage.** Device test · **Scope.** 10K conversation prompt, greedy, 131,072 positions · **Opened.** 2026-12-21

## Reason

During the [stock comparison](stock-01.md) the 10K conversation workload produced different greedy output in LWIE and llama.cpp. Every other measured workload matched.

## Explanation

The first difference is at zero-based output index 770, byte offset 3258. Stock emitted token 49813 and LWIE emitted 29262. LWIE produced the same 1,024 IDs with the draft head on and off, so drafting is not the cause.

A score probe read both candidate rows after the same 10,000 prompt IDs and 770 output IDs. Stock favored 49813 by 0.00114059 logit units. LWIE favored 29262 by 0.00374413. Each engine reproduced its score bits on first use and after reset. The difference is therefore a small, repeatable numerical difference upstream of the vocabulary step. The layer or operation that produces it is unknown. FP16 prompt operands ([PREFILL-03](prefill-03.md)) and FP16 K/V ([KV-01](kv-01.md)) are untested suspects.

## Evidence

- [Report, conversation parity diagnostic](../../benchmarks/results/omnicoder-m5-pro-v2/report.md#conversation-parity-diagnostic)
- [Diagnostic procedure](../../benchmarks/results/omnicoder-m5-pro-v2/diagnostic/README.md) and [replay record](../../benchmarks/results/omnicoder-m5-pro-v2/data/results/conversation-replay.json)
- [Study closure note](../notes/2026-12-21-omnicoder-v0-0-1-benchmarks.md)
- **Missing.** A per-layer comparison of hidden states between the two engines.

## History

- 2026-12-21 · Reproduced and localized to the candidate scores. Performance comparison for this workload withheld.
- 2026-12-23 · Backfilled into the journal.
- 2026-12-24 · The 10K conversation still differs from stock on 0.5.0-alpha, in both rounds and visits of [STOCK-02](stock-02.md). [Report](../../benchmarks/results/omnicoder-m5-pro-v3/report.md#output-parity)

## Next step

Replay the prefix with FP32 prefill (`set_fp16_prefill(false)`) and compare token 770. If it still differs, dump the final normalized hidden state per layer group in both engines at that position and find the first layer where they separate beyond FP32 reduction-order noise.

# Switch the forms of the prompt pass one by one

oMLX gave its first token sooner than LWIE. [PREFILL-08](../investigations/prefill-08.md) records where the time goes and the changes that answer it.

Each change is a form that [`PromptForms`](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms.rs) switches with `LWIE_PROMPT_FORMS`, so that one build can time them beside the usual pass. The ones that keep every bit are the default of a session, each where its condition holds. `none` turns them off, which the device checks and the measurement need for their comparison. The forms that change the rounding wait for a fidelity run, outside `main`.

The compute crate was type-checked for arm64 macOS on Linux, and its Linux tests pass. On the M5 Pro the exact forms kept every bit in 176 runs at `49863dfd`. At 50,000 tokens they took part in a combination that read the prompt 2.0 s sooner. The [device checks](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms_check.rs) of longer prompts and the measurement of this set are open.

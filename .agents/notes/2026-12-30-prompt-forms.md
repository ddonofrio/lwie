# Switch the forms of the prompt pass one by one

oMLX gave its first token sooner than LWIE. [PREFILL-08](../investigations/prefill-08.md) records where the time goes and eight changes that answer it.

Each change is a form that [`PromptForms`](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms.rs) switches with `LWIE_PROMPT_FORMS`, so that one build can time them beside the usual pass. None is on without the variable. A form that wins becomes the default and loses its switch, and one that does not leaves the code after a review.

The compute crate was type-checked for arm64 macOS on Linux, and its Linux tests pass. No device ran the forms. The [device checks](../../modules/apple-m5-pro/qwen3.5/compute/src/prompt_forms_check.rs) and the measurement are open.

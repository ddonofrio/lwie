"""Expected shared Qwen module settings during paired execution."""

MODULE = dict(
    prefill="fp16",
    prefill_attention="auto",
    prefill_width=0,
    attention="chunked",
    attention_matrix="auto",
    chunked_reader="auto",
    kv_sharing="auto",
)

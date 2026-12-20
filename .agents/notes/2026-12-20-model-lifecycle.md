# Specify local model selection and replacement

The [client design](../../docs/future/serving.md) gave exact local files priority and introduced interactive disambiguation. The [SDK decision](../../docs/architecture/selection.md) made model lifetime independent of module lifetime and distinguished request overrides from session settings. We checked the local links and traced the cases for a shared module, a replacement and a busy model. Executable cases remained part of SDK and CLI implementation.

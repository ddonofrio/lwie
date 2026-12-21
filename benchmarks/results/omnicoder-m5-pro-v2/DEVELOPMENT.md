# Maintaining the v0.0.1 benchmark release

Follow the [benchmark development guide](../../DEVELOPMENT.md) and the [project workflow](../../../DEVELOPMENT.md). Use the [measurement method](method.md) to interpret results and the [reproduction guide](reproduce.md) to run the validation commands.

## Preserve the measured record

Keep the original manifest and ledger, the parent cut and linked individual schedule, and both capacity-matched parallel bundles. Preserve every start, terminal outcome, exclusion and reason for missing coverage. Keep the 131,072-position individual matrix separate from the 51,200-position 50K study and the 12,288-position 10K study. Use each parallel study’s own one-lane controls. Treat a change to workloads, controls, build identity or measurement boundaries as a new, linked experiment.

Replay the exact token IDs and decoded output bytes for every measured lane. Confirm the effective mode, capacity, native clocks and reset evidence. The individual report uses eight matched rounds at 10K and 20K coding. The remaining admitted individual cells and both parallel studies use one observed round per visit. Label single-round values as descriptive and reserve confidence intervals for the replicated observations. Keep the first and reset visits in separate files.

## Regenerate and verify the publication

Use the [individual release tool](protocol/release.py) and [parallel evidence tool](parallel/evidence.py) to package the validated workspaces. Reproduce both packages offline from their checksums before generating the [report](report.md) with the [report generator](protocol/closing.py). Verify the report against the reproduced Markdown and trace each plotted row through its CSV, manifest and ledger. Check the figure number, visit, MTP mode, capacity, units and sample count before updating links.

Keep measured values in generated artifacts. Update [the method](method.md) for changes to interpretation, [the commands](reproduce.md) for changes to replay, and [the index](README.md) for changes to the release layout. Use the [benchmark test instructions](reproduce.md#verify-the-instruments) for changes to the drivers, reporting or archive validation.

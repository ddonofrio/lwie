# Remove labels of missing working notes

Comments and assertion messages in the Qwen3.5 compute library cited working notes by labels such as C5, C7, D49, M2, P23, P29, P55 and R1. No such notes exist in the repository or its history, and the maintainer identified the labels as leftovers. The labels were removed and each technical statement kept. The [investigation journal](../investigations/README.md) records the affected techniques as Unrecorded, and the maintainer closed those entries as they stand.

Test names and the `LWIE_D52_PREPARED` switch keep their D02 and D52 prefixes. Renaming them needs a build on the M5 Pro.

Validation: `cargo fmt -- --check` and the documentation checks on Linux. The edits touch comments and string literals only. The compute library builds only on macOS, so compilation of the edited files is pending on the macOS job or the M5 Pro.

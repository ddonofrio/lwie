# Keep a journal of investigations

Issue [#22](https://github.com/ddonofrio/lwie/issues/22) asked for a record of every investigation and a rule to check it before starting a new one. The research guide told contributors to read a module's experiment index, and no such index existed. Results were spread across benchmark reports, development notes and code comments.

The [investigation journal](../investigations/README.md) now holds one entry per question with its reason, explanation, status, evidence and next step. Twenty-five entries were backfilled from the repository at `ea92652`. Eight rest on published reports. Two open the studies of issues #21 and #23. Fifteen are marked Unrecorded: the technique and its checks exist in the compute library, and the hypothesis record, measurements and decision are missing. Numbers in those entries come from code comments and were not rerun. The maintainer closed these entries as they stand: the past record is not reconstructed, and a new measurement opens a new entry.

Comments and assertion messages in the compute library cited working notes by labels such as C5, C7, D49, M2, P23, P29, P55 and R1. No such notes exist in the repository or its history, and the maintainer identified them as leftovers. The labels were removed and each technical statement kept. Test names and the `LWIE_D52_PREPARED` switch keep their D02 and D52 prefixes, because renaming them needs a build on the M5 Pro.

Each location follows [the placement rule](../../docs/DEVELOPMENT.md), which this change adds to the documentation guide because that guide already owns "one home per topic".

- The journal sits in `.agents/` beside the development log. That folder holds project records, and the documentation index covers shipped behavior only.
- The rules for keeping an entry live in the journal's own README, so that a reader of the index sees them.
- The [research guide](../../modules/research.md) keeps the method. Its "experiment index" sentence and its closing step now point to the journal.
- The [project workflow](../../DEVELOPMENT.md) requires the journal check in step 1 and the status update in step 5, because investigations also happen outside modules.
- [AGENTS.md](../../AGENTS.md) names the journal inside standing order 5, which already lists the records to update.
- The documentation index, the module guide, the benchmark guide and the pull request template link to it where they mention experiments.

[The documentation check](../../scripts/check_docs.py) now requires each entry to be linked from the journal index and to carry exactly one status line. A new case in [the tests](../../scripts/test_docs.py) failed before the rule existed.

Validation: `./scripts/check` on Linux. The change is editorial apart from the check and the reworded comments and assertion messages, and runtime behavior stays the same. The compute library builds only on macOS, so its edited files were formatted and reviewed and their compilation is pending on the M5 Pro or the macOS job. No model was loaded and no measurement was run. The version moved to `0.1.2-alpha` under the release rule.

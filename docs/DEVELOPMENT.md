# Writing LWIE documentation

Follow the [project workflow](../DEVELOPMENT.md). Write in English, in the affirmative. Lead with the reader's task. Use “only if” to state a necessary condition, and name the check that establishes it.

Give every topic one home. Link each project directory's README from its immediate parent. Keep GitHub metadata in `.github/` and link to its template and workflow directly so GitHub displays the root README. Link local development instructions near the top of the neighboring README. Update the index with every move.

Place a new rule in the guide that already owns its topic, and extend that guide's existing text. Link the rule from each guide that sends a reader to the topic. Add a rule to [AGENTS.md](../AGENTS.md) only if it applies to every change, and then inside the standing order it belongs to. A contributor who starts at `AGENTS.md` reaches every rule by following links. Explain the chosen location in the development note.

Describe verified behavior in user guides. Record durable decisions under [architecture](architecture/README.md). Record questions under study, with rejected and inconclusive results, in the [investigation journal](../.agents/investigations/README.md). Update the relevant component guides and their index entries when a feature ships.

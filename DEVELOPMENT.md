# Developing LWIE

**Performance by default is the first acceptance rule.** A module qualifies only if an ordinary SDK load selects the fastest verified execution for that device and workload and applies the independent model profile. Demonstrate both in the [module checks](modules/DEVELOPMENT.md).

## Local checks

For a new environment, follow the [installation and verification walkthrough](docs/install.md).

Use Git, Python 3.9 or newer, stable Rust with rustfmt and Clippy, and Lefthook 2. On macOS, install the command line tools and use Homebrew for Lefthook. From a fresh clone run

```sh
rustup component add rustfmt clippy
brew install lefthook
lefthook install
./scripts/check
```

The [continuous integration workflow](.github/workflows/check.yml) runs the [contributor checks](scripts/README.md) on macOS and Linux. It checks each pull request and each commit on `main`. A newer commit in a pull request cancels its older run, and runs on `main` always finish. Lefthook runs them locally before each push. Pre-commit checks staged documentation, change records and source formatting. Run device checks separately on the supported hardware and report their status.

## One change at a time

1. Read the [project overview](README.md), [standing orders](AGENTS.md) and relevant local guides. Name the problem, smallest useful change, affected interfaces and acceptance criteria. If the change needs a design, follow [design, implementation and review](#design-implementation-and-review). Before an investigation, search the [investigation journal](.agents/investigations/README.md) and follow [its rules](.agents/investigations/README.md#before-you-start). Start only if the journal has an entry for your question, opened or continued by you.
2. Write a focused test first and record why it fails. For an editorial change, state the reading or navigation check that verifies it.
3. Implement the smallest change that satisfies the test. Protect the reference behavior. For inference work, pin the sources, tools, weights, flags and expected outputs before editing.
4. Run the focused check, full relevant suite and documentation checks. Report commands, actual counts and outcomes separately for passed, failed and pending work. A pending required check keeps acceptance open.
5. Update [current documentation](docs/DEVELOPMENT.md), the parent index and a [dated development note](.agents/notes/README.md) with the change. For an investigation, update its journal entry and index row with every change of stage or status. Use affirmative English. State mandatory rules with precise conditions.
6. Submit one independently reviewable change with an imperative title. Complete the [pull request template](.github/PULL_REQUEST_TEMPLATE.md) with risks, evidence, approval requirements and rollback. Every pull request gets a [peer review](#design-implementation-and-review). Merge only after the required checks pass and the maintainer authorizes it.

Keep model weights, user prompts, credentials and machine-specific logs in local storage. Publish small synthetic fixtures and reviewed evidence summaries. Match every dependency's license to its distribution and retain attribution and notices.

## Design, implementation and review

When agents do the development, the work is divided by role:

1. The most capable model available, for example Astra, Fable or Gemini Pro, designs the feature and writes its ticket on GitHub.
2. The general-purpose model, for example Gemini Flash, Opus or Sol, writes the code, the documentation and everything else, and opens the pull request.
3. The pull request goes back to the same model that wrote the ticket, so that it keeps the context. It approves the work or leaves its notes.

This development is sensitive, so every pull request gets a peer review, with or without a prior ticket. When the maintainer is available, an agent can ask them for it. When the maintainer is away, the most capable model approves the pull request or leaves its notes.

## Commit attribution

The designer of a change is its Git author. Use the person's configured name and email for a human design. Credit an implementing agent as co-author. Use the agent's identity for an agent design, including work requested by a person. Add other contributors with `Co-authored-by: Name <email>` after a blank line. Preserve trailers when squashing and retain existing history.

| Agent | Git identity |
| --- | --- |
| Codex | `Codex <codex@openai.com>` |
| Claude | `Claude <noreply@anthropic.com>` |
| Kilo Code | `Kilo Code <240665456+kiloconnect[bot]@users.noreply.github.com>` |
| GitHub Copilot | `Copilot <198982749+Copilot@users.noreply.github.com>` |
| Cursor | `Cursor Agent <cursoragent@cursor.com>` |
| DeepSeek Harness | `DeepSeek Harness <288162816+deepseek-harness@users.noreply.github.com>` |
| LittleWhale | `LittleWhale <agent@littlewhale.invalid>` |

## Releases

<<<<<<< HEAD
LWIE has one version across its components, currently `0.20.0-alpha`. Increment it in every change merged to `main`: raise minor for a feature and patch for a fix, documentation or maintenance. Keep the current [stage suffix](#version-stages) in every increment. Update the workspace and compute manifests, every lock file, the [README](README.md) and the [installation guide](docs/install.md) together. Before stability, implement the current contract directly and reset saved development data when formats change.
=======
LWIE has one version across its components, currently `0.20.2-alpha`. Increment it in every change merged to `main`: raise minor for a feature and patch for a fix, documentation or maintenance. Keep the current [stage suffix](#version-stages) in every increment. Update the workspace and compute manifests, every lock file, the [README](README.md) and the [installation guide](docs/install.md) together. Before stability, implement the current contract directly and reset saved development data when formats change.
>>>>>>> origin/main

### Version stages

The suffix of the version states what a user can expect from it. Only the maintainer changes the stage. Agents and other contributors keep the current one.

| Suffix | Stage | Meaning |
| --- | --- | --- |
| `-alpha` | Alpha | It already gives results. Some features are still in development and not ready to use. |
| `-beta` | Beta | Every feature is usable. It has not been tested enough. |
| `-rc` | Release candidate | It is a candidate for the stable release. |
| None | Stable | It is the stable release. |

### Publication

Published versions follow [Semantic Versioning](https://semver.org/). A maintainer can choose a release candidate or proceed directly to `1.0.0`. Pin the source, fixtures, features and supported combinations. Confirm the public contract and run correctness, device, integration, documentation and performance acceptance. On explicit release approval, update version metadata, create an annotated `v<version>` tag and publish matching GitHub release notes with evidence and limitations. Protect published tags. From the stable API onward, increment patch for compatible fixes, minor for compatible features and major for breaking changes.

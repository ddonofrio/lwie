# Check each pull request once

The [workflow](../../.github/workflows/check.yml) ran twice for every push to a pull request: once for the push and once for the pull request. Several branches pushing at the same time left 13 macOS jobs waiting on 24 December 2026, and GitHub cancelled jobs that waited 15 minutes without a machine.

The push run now covers `main` alone. A newer commit in a pull request cancels the older run of that pull request. Every run on `main` has its own concurrency group, so a later merge leaves it running.

A branch without a pull request runs no checks on GitHub. Run `./scripts/check` there, or open a draft pull request.

Validation: the workflow parses as YAML and the documentation check passes. The pull request that adds this change shows a single run, and the merge shows the run on `main`.

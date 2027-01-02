# Run the documentation check on Windows

[Development log](README.md) · [Contributor checks](../../scripts/README.md)

On Windows the [documentation check](../../scripts/check_docs.py) read the guides in the system's code page and stopped at the first character outside it. It also built paths with backslashes, which never match the paths of Git, so five of its [tests](../../scripts/test_docs.py) failed.

It now reads UTF-8 and handles the paths of the repository with forward slashes on every system. The five tests pass on Windows, and the check reads the whole tree. macOS and Linux have not run the change.

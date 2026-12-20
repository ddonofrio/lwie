# Start a local model and attach a console

Added the [terminal client](../../cli/README.md), launcher and release build. Three client tests covered literal lookup, GGUF labels and typed parameters. Six service tests passed with synthetic models, including scripted console settings, separate working directories, SIGINT in both client modes and service restart. The case-sensitive priority check runs with candidates in separate directories for macOS filesystems.

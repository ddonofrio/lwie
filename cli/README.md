# Use LWIE from a terminal

From the repository root, run `./lwie -m omnicoder`. The launcher builds the release binaries on first use. The CLI finds a local file, starts the [daemon](../daemon/README.md) if needed and asks it to load the model. The daemon owns the model. The CLI displays the file, module, profile, endpoint and request activity.

Use `./scripts/build` after changing the source. Add the release directory to your path for the examples below.

```sh
export PATH="$PWD/target/release:$PATH"
lwie --help
lwie -m omnicoder --help
```

Model-aware help inspects the directory and shows the module and profile settings before allocating weights. It also shows active values for the same resident file. See [development](DEVELOPMENT.md) for client changes.

## Load, chat and release

```sh
lwie -m omnicoder
```

Wait for `Ready`. Use the printed address with a [local OpenAI client](../daemon/README.md#connect-an-application). The terminal reports request arrival, queue time, first token, final count and generation rate after the first token. Press `Ctrl+C` to close the terminal client. The daemon keeps serving. Open another terminal for a conversation.

```sh
lwie --console
```

To start directly in the console, use `lwie -m omnicoder --console`. Enter a message to stream an answer. With Qwen4 the reasoning comes first, dimmed in a terminal, then a blank line and the answer. Try these lines inside the console.

```text
settings
set enable-thinking=false
set top-k=24
Which number comes after 41?
export settings.json
reset
exit
```

| Command | Effect |
| --- | --- |
| `help`, `list` | Show console help or the resident model |
| `settings` | Show available controls, scopes, defaults and active values |
| `set key=value` | Set a shared session value for subsequent requests |
| `reset` | Restore all settings from the original load |
| `clear` | Start a new conversation in this client |
| `export`, `export FILE` | Print a configuration snapshot or create a new file |
| `eject` | Release the resident model and clear conversation history |
| `load NAME` | Find and load a model, reusing a matching resident |
| `exit`, `Ctrl+C` | Leave the daemon running and show release instructions |

Use the following commands at the shell. `eject` releases model memory. `stop` also closes the service.

```sh
lwie status
lwie list
lwie export
lwie eject omnicoder-9b
lwie stop
```

## Local lookup

A model is a GGUF file, or [a folder of safetensors](../modules/checkpoint/README.md) as Hugging Face and MLX publish it. Name the folder itself, for example `lwie -m ~/Models/Qwen3.5-9B-MLX-4bit`.

A path containing a directory points to that file or folder. A bare exact filename in the current directory wins. For all other queries, LWIE checks files in the current directory and recursively searches the following libraries.

- `LWIE_MODEL_PATH` contains additional roots separated by colons.
- Unsloth Studio and Hugging Face share a cache. Set `HF_HUB_CACHE` or `HF_HOME` to select its location. The usual path is `~/.cache/huggingface/hub`. LWIE also searches `models`, `library` and `exports` inside `~/.unsloth/studio`.
- LM Studio libraries include `~/.lmstudio/models` and `~/.cache/lm-studio/models`.

LWIE compares filenames, repository labels and available GGUF display names. It tests whole names before literal substrings. At each stage, it tries the original case first and then compares case-insensitively. A space, hyphen or underscore always keeps its meaning. Use quotes around a name containing spaces.

A model in several parts, such as `name-00001-of-00002.gguf`, counts once, by its first part. Multiple links to the same file count once. One match selects it. Several matches prompt for a number in a terminal. Scripts receive the candidates and an instruction to specify a full path. The daemon always receives an absolute path.

A GGUF comes first. A name selects a folder of safetensors only when no GGUF matches it. Give the path to load the folder when both are there.

## Launch settings

Try `lwie -m omnicoder -c 8192 -n 128 --temp 0.6 --top-k 20 --top-p 0.95 --seed 0`. Use `--enable-thinking false` to select the direct answer template. The standard controls follow familiar [llama.cpp names](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/arg.cpp) where behavior matches.

Use `--set key=value` for any control described by model-aware help. For example, `--set attention-matrix=from:4096` selects a matrix threshold. Repeat `--set` for additional controls. Use the module defaults for the optimized path. For a change marked `load`, eject the model and load it with the new setting.

## Service settings

`lwie start` launches the service with its saved [local policy](../daemon/README.md#local-policy). `lwie config` shows the active settings and credential status. After providing a key, run the following to make the catalog public and require a key for inference.

```sh
lwie config auth.enabled=true auth.models=false auth.inference=true --persist
```

A command with `--persist` also updates the next startup. A command with just the settings applies for the life of the daemon. `lwie reload` reads the saved file and credentials. `lwie restart` starts a fresh, empty service. Use `lwie config log=debug` for control events and `lwie config log=info` to restore normal logging.

## Discover new modules

Use `lwie refresh` or `Client::refresh` after installing [trusted native modules](../module-api/README.md) or [model profiles](../profiles/README.md). The active model retains its library and settings. The next selection uses the updated catalog.

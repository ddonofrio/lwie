# Build, install and verify LWIE on a Mac

This guide takes the beta from a clean checkout through a local service, an HTTP request and an embedded Rust request. Run the shell blocks in order in one native Apple silicon terminal. Use one loaded model at a time.

## 1. Check the target

The verified combination is a Mac mini with **Apple M5 Pro, 24 GB unified memory, macOS 27.2.1** and the Tesslate OmniCoder-9B Q8_0 GGUF. Use the [Qwen3.5 module](../modules/apple-m5-pro/qwen3.5/README.md) with the [OmniCoder profile](../profiles/omnicoder-9b.json). This build targets arm64 macOS and the Metal GPU named `Apple M5 Pro`. Use the tested OS and SDK for the optimized FP16 path. The [Metal 4.1 library](../modules/apple-m5-pro/qwen3.5/compute/src/native_encoder.m) requires a macOS 27 SDK at build time and macOS 27 or later at runtime. That availability check describes one code path. The oldest OS for the complete application remains an open verification question.

```sh
uname -m
sw_vers
sysctl -n machdep.cpu.brand_string hw.memsize
system_profiler SPDisplaysDataType
df -h "$HOME"
```

Look for `arm64`, Apple M5 Pro and Metal support. Reserve 9.53 GB for the GGUF plus space for developer tools, Cargo downloads and build products. Allow 20 GB of free space after installing the toolchain for a working copy with one GGUF. This is a planning allowance. Actual build size depends on the targets you build. Leave headroom for macOS and the application. The [100K memory table](../benchmarks/results/sdk-2026-12-20/README.md#peak-memory-by-process) shows device allocation and process footprint separately. Those measurements overlap in unified memory.

## 2. Install build tools

Install Apple's [Command Line Tools](https://developer.apple.com/library/archive/technotes/tn2339/_index.html) and complete the system installer. They supply Git, Clang and the Apple SDK. A full Xcode installation can also provide the active developer directory.

```sh
xcode-select --install
```

Install [Rust through rustup](https://rust-lang.org/tools/install/) with the default stable toolchain. Pin the version for this build. The [build script](../modules/apple-m5-pro/qwen3.5/compute/build.rs) uses `xcrun` to build the Objective-C bridge. The module compiles the Metal kernels at load.

```sh
xcode-select -p
xcrun --sdk macosx --show-sdk-version
xcrun --sdk macosx clang --version
git --version
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
rustup toolchain install 1.100.1
export RUSTUP_TOOLCHAIN=1.100.1
rustc -Vv
cargo -V
```

The local binaries use the Apple system frameworks and the installed module. Python, Lefthook and the stock benchmark toolchain serve separate developer workflows below.

## 3. Build from the pinned source

Use a fresh directory. The tag `v0.59.25-beta` fixes the application and module sources. `--locked` uses the committed dependency versions.

```sh
mkdir -p "$HOME/src"
cd "$HOME/src"
git clone https://github.com/ddonofrio/lwie.git lwie-beta
cd lwie-beta
git switch --detach v0.59.25-beta
git rev-parse HEAD
unset CARGO_TARGET_DIR LWIE_MODULE_PATH LWIE_PROFILE_DIR
./lwie --help
```

On first use the [launcher](../lwie) calls [scripts/build](../scripts/build) if one of the release artifacts is missing. It also builds the [Qwen4 module](../modules/apple-m5-pro/qwen4/guide.md). Expect terminal usage information after compilation. To rebuild after an edit, run the equivalent Cargo command explicitly.

```sh
cargo build --target-dir target --release --locked -p lwie-cli -p lwied -p lwie-module-qwen35
ls -lh target/release/{lwie,lwied,liblwie_module_qwen35.dylib}
du -sh target
```

## 4. Install the client, service and library

Keep all three in one private directory. The CLI starts the neighboring `lwied`. The SDK looks beside the executable for trusted libraries. A custom `LWIE_MODULE_PATH` replaces that search with a colon-separated list of trusted library files or directories. `LWIE_PROFILE_DIR` adds profile JSON files to the built-in profiles. Keep both variables unset for the first run.

```sh
export LWIE_BIN="$HOME/.local/opt/lwie-beta/bin"
install -d -m 755 "$LWIE_BIN"
install -m 755 target/release/lwie target/release/lwied "$LWIE_BIN/"
install -m 644 target/release/liblwie_module_qwen35.dylib "$LWIE_BIN/"
export PATH="$LWIE_BIN:$PATH"
command -v lwie
lwie --help
```

## 5. Verify the model

Use the [pinned Tesslate file](https://huggingface.co/Tesslate/OmniCoder-9B-GGUF/blob/c06117a99179f36962d782946970726b9fc9e533/omnicoder-9b-q8_0.gguf). Set `MODEL` to an existing absolute path ending in `.gguf`, or run `unset MODEL` if it names another model and download the file into a dedicated model directory. With a cached blob named by its digest, use a symbolic link as shown below. This block checks the full file against the [artifact record](../benchmarks/results/omnicoder-mtp-identity.json). The SDK separately matches the GGUF header fingerprint for the template, tokenizer and profile.

```sh
mkdir -p "$HOME/Models"
export MODEL="${MODEL:-$HOME/Models/omnicoder-9b-q8_0.gguf}"
if [ -f "$MODEL" ] && [ "${MODEL##*.}" != gguf ]; then
  linkdir=$(mktemp -d "$HOME/Models/omnicoder.XXXXXXXX")
  ln -s "$MODEL" "$linkdir/omnicoder-9b.gguf" &&
    export MODEL="$linkdir/omnicoder-9b.gguf"
fi
if [ ! -f "$MODEL" ]; then
  curl -fL --retry 3 -C - -o "$MODEL.part" \
    https://huggingface.co/Tesslate/OmniCoder-9B-GGUF/resolve/c06117a99179f36962d782946970726b9fc9e533/omnicoder-9b-q8_0.gguf &&
    mv "$MODEL.part" "$MODEL"
fi
printf '%s  %s\n' 3bb360f0d5bf788503dcd751e704760173298a35b26602dfb939474d87745732 "$MODEL" | shasum -a 256 -c -
```

Continue only after `OK`. If the download stops, run the block again and it continues where it stopped. The `.gguf` symlink reuses existing weights in place.

The module drafts tokens with a prediction head when `nextn-only.gguf` is in the model's folder. Generation then verifies several tokens per pass and returns the same output. Create the 259 MB file with the script below. It reads 15 tensors from the [pinned donor](../benchmarks/omnicoder-mtp.md) and writes the file after its SHA-256 matches. With a full local copy of the donor, add `--donor` and its path. The head and its workspace use about 0.84 GB more device memory at the default context. Generation runs plain steps when the file is absent.

```sh
python3 -B scripts/prediction_head.py "$MODEL"
```

For name-based selection set `LWIE_MODEL_PATH` to a colon-separated list of roots. The [CLI](../cli/README.md) also searches the current directory and common Hugging Face, Unsloth Studio and LM Studio locations. An absolute path fixes the exact artifact for this walkthrough.

## 6. Start the service and chat

Use a private service directory for this session. The default [daemon policy](../daemon/README.md#local-policy) listens at `127.0.0.1:8080` and allows local requests. It also opens `127.0.0.1:8081` for [embeddings](../daemon/README.md#embeddings). Choose a free port in `config.json` if another application uses one of them. For a shared machine, follow the linked policy to set an API key and enable authentication before starting. The policy controls listing, inference and management separately.

Model-aware help starts the control service and inspects the file before allocating weights. Create the private service directory **before** using it. To request a free port, put `{"listen":"127.0.0.1:0"}` in `$LWIE_HOME/config.json` before the first client command.

```sh
export LWIE_HOME=$(mktemp -d "$HOME/.lwie-check.XXXXXXXX")
lwie -m "$MODEL" --help
lwie -m "$MODEL"
```

Wait for `Ready`, the selected profile, the module and the address. Press **Ctrl+C** to leave the logs. The daemon keeps the model resident. Use the same terminal for the remaining commands.

```sh
lwie status
lwie config
lwie export
lwie --console
```

Confirm the module `apple-m5-pro/qwen3.5` and the model `omnicoder-9b`. Check for context 102400, FP16 prefill, automatic block width (0), chunked attention, automatic reader selection and `mtp-head` set to `auto`. `lwie status` reports whether multi-token prediction is on, or why it is off. The initial profile enables thinking with temperature 0.6, top-k 20 and top-p 0.95. These controls describe the requested policy. The [execution guide](architecture/qwen35-metal.md) explains how actual kernel choices depend on the input. Type these lines at the console prompt, waiting for the reply before resetting the session.

```text
settings
set enable-thinking=false
Reply with the number after 41.
reset
exit
```

Use the scheme, host and port printed at startup. For a displayed endpoint of `http://127.0.0.1:8080/v1`, set `LWIE_URL` to `http://127.0.0.1:8080`. The commands append each route to this origin. They use the default loopback policy. Health describes the process. The model list and generated assistant message show that inference is available.

```sh
export LWIE_URL=http://127.0.0.1:8080
curl -fsS "$LWIE_URL/health"
curl -fsS "$LWIE_URL/v1/models"
curl -fsS "$LWIE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnicoder-9b","messages":[{"role":"user","content":"Reply with the number after 41."}],"enable_thinking":false,"max_tokens":32}'
lwie eject omnicoder-9b
curl -fsS "$LWIE_URL/v1/models"
lwie stop
```

Expect an empty model list after ejection. The last command also closes the listener. `LWIE_HOME` selects the service settings and control socket for each client in this shell.

## 7. Verify the embedded SDK

Run the [Rust example](../sdk/examples/chat.rs) after stopping the daemon. It loads the model in the caller, prints the selected configuration and streams one reply. The final statistics and a successful exit complete the check.

```sh
cargo run --release --locked -p lwie --example chat -- "$MODEL" "What is 4 + 5?"
```

## 8. Contributor checks

Contributor checks use Python 3.9 or later and Lefthook 2. Benchmark tools require Python 3.11 or later. This walkthrough uses Python 3.13 for both. With [Homebrew](https://brew.sh/) installed, run the following from the checkout. `HOMEBREW_NO_ASK=1` skips the question that recent versions of Homebrew ask, which would otherwise take the next lines as its answer. The first six commands prepare tools and display their versions. The final script combines the individual checks above it with the module boundary and service checks.

```sh
HOMEBREW_NO_ASK=1 brew install python@3.13 lefthook
export PATH="$(brew --prefix python@3.13)/libexec/bin:$PATH"
python3 --version
lefthook version
rustup component add rustfmt clippy
lefthook install
cargo fmt -- --check
cargo clippy --locked --workspace --all-targets --no-deps -- -D warnings
cargo test --locked --workspace
python3 -B scripts/check_docs.py
./scripts/check
```

A passing run exits with status zero. The [compute guide](../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md) identifies device and external-fixture cases. Run the tokenizer smoke check on the verified file.

```sh
export LWIE_TEST_GGUF="$MODEL"
cargo test --locked --release --manifest-path modules/apple-m5-pro/qwen3.5/compute/Cargo.toml --test local_tokenizer -- --ignored --test-threads=1
```

Successful deployment establishes a working SDK and service. Performance acceptance uses separate [benchmark dependencies and checks](../benchmarks/DEVELOPMENT.md), fixed inputs, matching outputs and repeated hardware measurements.

## Troubleshooting

| Symptom | Next action |
| --- | --- |
| The hardware or SDK check selects a different target | Run `uname -m` in a native terminal, check the GPU name and select an Apple developer directory with the macOS 27 SDK. |
| Git, Clang or Rust tooling is missing | Complete the system installer, open a fresh shell and source `"$HOME/.cargo/env"`. Check `xcode-select -p` and `rustup show`. |
| Linking or shader compilation stops | Check the first compiler diagnostic, `xcrun --sdk macosx --show-sdk-version` and disk space. Rebuild the three artifacts together from the pinned checkout. |
| The GGUF fails identification | Check the full digest, the absolute path and the [profile fingerprint](../profiles/README.md). Select the pinned Q8_0 export. |
| Memory admission fails | Eject the existing resident, close other memory-intensive apps and check available memory. Use `lwie -m "$MODEL" -c 8192` for a separate short-context check. |
| The loader reports an unavailable module | Use `command -v lwie`, inspect all three neighbors and check `LWIE_MODULE_PATH`. Use `lwie restart` to refresh the service environment. |
| The service fails to start or connect | Check `LWIE_HOME`, `lwie status`, `lsof -nP -iTCP:8080 -sTCP:LISTEN` and the configured credentials. Use the same service directory and printed endpoint in every client. |

## Verification record

On 29 December 2026 the whole guide ran on the Mac mini at `5c0292e3`, 0.58.36-beta, on macOS 27.2.1 with Command Line Tools 27.3 and Rust 1.100.1. Command Line Tools and rustup were already there, and the GGUF was a link to an existing file that passed the checksum.

- The service reached `Ready`, the console and HTTP answered 42, and the SDK example answered 9.
- `scripts/check` passed 707 Rust tests, with 109 ignored, and 43 and 19 Python tests. The tokenizer check passed.
- Homebrew stopped at a question, so section 8 now skips it. The corrected line had not run on the Mac that day.
- The download of the GGUF ran in full on Linux, and its sum matched. The one of the prediction head ran on both.

On 31 December 2026 the whole guide ran again on the Mac mini, in an empty home folder, at `83c6fef5`, 0.59.24-beta. No command failed. The tag `v0.59.25-beta` has the same engine, client and service code, and adds a newer report, the tag in the guides and the version number.

- The service reached `Ready` with multi-token prediction on. The console and HTTP answered 42, and the SDK example answered 9.
- `scripts/check` passed 761 Rust tests, with 125 ignored, and 47 and 25 Python tests. The tokenizer check passed. The corrected Homebrew line of section 8 ran too.
- Xcode, with the macOS SDK 27.3, and rustup were already there, so the installers of section 2 did not run. The GGUF was a link to an existing file that passed the checksum.

The earlier record is of the 0.0.1 base.

On 21 December 2026 a developer cloned [the 0.0.1 base](https://github.com/ddonofrio/lwie/commit/5f618bdbecd33383d7862dac5c0339b52b2c8852) into an empty directory on an existing Mac mini. The checkout stayed clean. The host was Mac17,16 with Apple M5 Pro, 16 GPU cores, Metal 4, 24 GiB unified memory and macOS 27.2.1 (26B131).

| Step | Observed outcome |
| --- | --- |
| Developer tools | Git 2.54.0 (Apple Git-157), Command Line Tools with macOS SDK 27.2, Apple Clang 21.0.0, rustup 1.29.4, Rust and Cargo 1.100.1, CPython 3.13.17, Lefthook 2.3.3 |
| Installation | The launcher built all three release products. The explicit locked build reused them. The initial target occupied 198 MiB and the installed files used 5.5 MiB. The full checks took the two build directories to 922 MiB and 263 MiB. |
| Model | The existing 9,527,501,120-byte GGUF passed the full-file checksum. An absolute `.gguf` symlink selected the cached file. |
| Service | A private service directory and port 8080 reached `Ready`. The settings matched section 6. Ctrl+C detached the client. The console and HTTP each returned 42. HTTP counted 21 prompt and 3 reply tokens. Ejection produced an empty catalog. Shutdown closed the listener and control socket. |
| SDK | The example answered 9, emitted 102 tokens and stopped normally. The module reported 13,299,777,536 Metal bytes at capacity 102400. The peak process footprint was 13,522,067,328 bytes. |
| Contributor checks | Formatting, Clippy, 22 workspace tests and all 86 Markdown files passed. The full script passed 205 Rust tests plus 8 Python documentation and 10 service tests. Rust marked 75 tests as ignored. The explicit release tokenizer check passed. `lefthook run pre-commit --force` and `lefthook run pre-push --force` passed. |

This was a **clean-checkout test**. The host already had the required developer tools and a verified local model. The walkthrough used the installed stable alias for Rust 1.100.1, an existing Python 3.13 environment and temporary installation directories. Fresh system installation, a new weights download and the optional alternate port remain separate checks.

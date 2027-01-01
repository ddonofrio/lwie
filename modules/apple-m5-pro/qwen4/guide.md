# Get and use Qwen4-35B-A3B

[Back to the module](README.md) · Settings and request rules are in [the module's reference](plugin/README.md)

This guide takes a Mac from the model files to a first reply. It is for people who try the module while LWIE is in [beta](../../../DEVELOPMENT.md#version-stages). **Steps 1 to 4 have run on one Mac mini, except the downloads, which ran on Linux.** [What has run](#what-has-run) says which commands were tried and where, and [Speed and memory](#speed-and-memory) gives the figures measured so far.

## 1. Check the Mac

| Need | Value |
| --- | --- |
| Chip | Apple M5 Pro. The service refuses any other one |
| Memory | 24 GB. The module plans to keep the process under 20.03 GB, so close other large programs |
| System | macOS 27, the version of every device run so far. The build also needs the macOS 27 SDK |
| Disk | 32.83 GB for the files, plus room for the build. Keep them on the internal SSD, because replies read from them |

Install the build tools as in [steps 1 and 2 of the installation guide](../../../docs/install.md#1-check-the-target).

## 2. Get the files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `dflash2/model.safetensors` | 790,326,328 | `9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1` |
| `dflash2/config.json` | about 2,000 | |

The first two are the model, from [Unsloth's repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ4_XS). Take **revision `93903a4`**, as the commands below do. The publisher replaced the first file on 2026-12-07, and only the earlier one was tested with LWIE. **LWIE does not refuse the newer file, because both have the same header.** The check of the sums below is what tells them apart.

The last two are the draft, from [incoai's repository](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe). It guesses tokens that the model then checks, which makes replies faster. The model also runs without it. Both publishers use the Apache 2.0 licence.

```sh
export QWEN4="$HOME/Models/qwen4-35b-a3b"
mkdir -p "$QWEN4/dflash2"
get() {
  [ -f "$2" ] || { curl -fL --retry 3 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }
}
HF=https://huggingface.co
MODEL_AT=$HF/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ4_XS
DRAFT_AT=$HF/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe
for part in 1 2; do
  name=Qwen4-35B-A3B-UD-IQ4_XS-0000$part-of-00002.gguf
  get "$MODEL_AT/$name" "$QWEN4/$name"
done
get "$DRAFT_AT/config.json" "$QWEN4/dflash2/config.json"
get "$DRAFT_AT/model.safetensors" "$QWEN4/dflash2/model.safetensors"
```

If a download stops, run the block again. It continues where it stopped. Then check the files.

```sh
(cd "$QWEN4" && shasum -a 256 -c - <<'SUMS'
513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1  dflash2/model.safetensors
SUMS
)
```

Continue only after three `OK`. If you already have a file, put a symbolic link with the same name in the folder instead of a second copy. The two parts of the model need names that differ only in `00001` and `00002`.

## 3. Build and install

The [build script](../../../scripts/build) builds the client, the service and the modules of both models. Use the tag of [step 3 of the installation guide](../../../docs/install.md#3-build-from-the-pinned-source). If you did not follow that guide, get it first.

```sh
mkdir -p "$HOME/src"
cd "$HOME/src"
git clone https://github.com/ddonofrio/lwie.git lwie-beta
cd lwie-beta
git switch --detach v0.59.25-beta
```

Then build and install.

```sh
cd "$HOME/src/lwie-beta"
unset CARGO_TARGET_DIR LWIE_MODULE_PATH LWIE_PROFILE_DIR
./scripts/build
export LWIE_BIN="$HOME/.local/opt/lwie-qwen4/bin"
install -d -m 755 "$LWIE_BIN"
install -m 755 target/release/lwie target/release/lwied "$LWIE_BIN/"
install -m 644 target/release/liblwie_module_qwen4.dylib "$LWIE_BIN/"
export PATH="$LWIE_BIN:$PATH"
```

This folder is apart from an installation for other models. The SDK contains the profile of this model. **Leave `LWIE_PROFILE_DIR` unset, or keep the profile out of that folder**, because a second copy makes the model fail to load.

Optional: [the fan helper](../../../fan/README.md) keeps the GPU cool in sustained work. It is installed once with an administrator password.

## 4. Start and talk to it

Only one service can use port 8080, and only one model fits in memory. The service also opens port 8081 for embeddings, where this model does not appear. Stop a service that is already running with `lwie stop`, in the terminal that started it or with the same `LWIE_HOME`. A folder of its own keeps the settings of this one apart.

```sh
export LWIE_HOME="$HOME/.lwie-qwen4"
install -d -m 700 "$LWIE_HOME"
export MODEL="$QWEN4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
lwie -m "$MODEL" --help
lwie -m "$MODEL"
```

Name the **first** part. The module finds the second one beside it. `--help` reads the header only, and shows the module, the profile and every setting with its default. The second command loads the model. Wait for `Ready`, then press `Ctrl+C` to leave the log. The service keeps the model.

```sh
lwie status
lwie --console
```

`lwie status` says whether the draft is in use, or why not. The [terminal guide](../../../cli/README.md) has the console's commands. For an application, use the [HTTP API](../../../daemon/README.md) with the model `qwen4-35b-a3b`.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Name a moon of Jupiter."}],"max_tokens":512,"stream":true}'
```

The model reasons before it answers. The reasoning comes in `reasoning_content` and the answer in `content`. Send `"enable_thinking":false` for the answer alone, or `"reasoning_effort":"low"` for less reasoning.

```sh
lwie eject qwen4-35b-a3b
lwie stop
```

`eject` frees the memory and `stop` also ends the service. In a new terminal, set `LWIE_HOME` and `PATH` again before the first command, because the service takes them from the terminal that starts it.

## 5. Change a setting

The defaults are the tested configuration. [The reference](plugin/README.md) has the table of load settings and the rules for a request. A load setting needs `lwie eject` first.

| To | Use |
| --- | --- |
| Go on from more places in earlier text | `lwie -m "$MODEL" --set prefix-snapshots=3`. By default LWIE keeps one copy of its state, so the next turn of a conversation reads only what is new. [Such a turn](prefix-reuse.md) at 32,000 tokens gives its first token after 0.26 s instead of 11.30 s, measured with three copies. Three also serve a new message after tool calls, and another conversation with the same instructions. They cost 0.5% of the speed of a reply at that length. One shows no loss |
| Run without the draft | `lwie -m "$MODEL" --set draft=off` |
| Use a draft from another folder | `lwie -m "$MODEL" --set draft=/path/to/folder` |
| Leave more memory to other programs | `lwie -m "$MODEL" --set memory-ceiling=18000000000`. The module then holds fewer experts and reads more from the SSD |
| Give the experts the memory that short contexts leave unused | `lwie -m "$MODEL" --set short-saving=0`. [Below](#memory-and-disk) is what it is |
| Not guess from repeated text | `lwie -m "$MODEL" --set lookup=0`. By default LWIE also tries the tokens that followed the same last three tokens earlier in the request. That speeds up a reply that repeats its text, such as an edit of a file. It does not change what the model can answer |
| Keep no record of the experts that replies used | `lwie -m "$MODEL" --set expert-uses=off`. [Below](#what-the-service-remembers) is what the record is |
| Get the same reply every time | Send a `seed` with the request, and keep the load settings. This can cost speed |
| Get the most likely token each time | Send `"temperature":0`. Without a seed too, two almost equal tokens can change places from one reply to the next |

## Memory and disk

The [memory plan](compute/README.md#memory-plan) is a calculation from the sizes of the parts. The process stays under 20.03 GB by plan. This includes 0.90 GB that stays empty for a future image model, and 0.38 GB more that stays unused while the context holds up to 12,288 tokens. During a request the process took [18.8 GB at 4,000 tokens and 19.1 GB at 32,000](../../../benchmarks/results/qwen4-memory/README.md) at its peak, measured through the SDK.

The whole model does not fit, so the module keeps the recently used experts in memory, reads a missing one from the SSD, and reads the rows of the n-gram table from the second file. It also reads the rows of the token embedding and of two tables of the draft from their files, which saves 0.57 GB. **The files, the draft too, therefore have to stay in place while the model is loaded.**

During a reply, a monitor also shows a steady flow of small reads: 16 KiB of the model file about every 0.1 ms. They keep the SSD from resting, so that a missing expert arrives sooner. They end 20 ms after the last pass, and an idle service reads nothing. None of this writes to the disk.

A longer context leaves room for fewer experts. Of 10,240, the store held about 9,380 at 4,000 tokens and 9,350 at 32,000. The plan leaves about 8,800 at 131,072.

### While no request runs

LWIE keeps the memory of a loaded model ready until it unloads, so that the next reply starts fast. **That takes 6% to 7% of one processor core while idle.** After a pause of 60 seconds the first step takes 26 to 47 ms, instead of 127 to 141 without it. `LWIE_KEEP_RESIDENT_SECONDS` in the environment of the service sets a limit in seconds after the last request. Set it before the service starts, or run `lwie restart` with it set. Then the cost ends, macOS can take the memory back, and the next request starts slower. `lwie eject qwen4-35b-a3b` frees the memory and ends the cost at once.

These figures are of the engine alone on the Mac mini, on 2026-12-25 ([issue #136](https://github.com/ddonofrio/lwie/issues/136)). Through the service they are not measured yet.

### What the service remembers

The service writes one file of 41 KB in its folder, `$LWIE_HOME`, with a name like `qwen4-….uses`. It counts which experts the replies used, so that the next load puts those in memory first and the first reply starts faster. **It holds no text, but it tells roughly what kind of text the replies were.** Delete the file to forget them, or keep none with `expert-uses=off`.

## JSON, tools and other clients

- **Guaranteed JSON.** `response_format` with `json_object` or `json_schema` holds the answer to JSON or to your schema. The model still reasons freely before it.
- **Forced tool calls.** `tool_choice` `required` makes the reply one or more calls, and a named function makes it one call of that function. `strict: true` in a function holds the arguments to its parameters.
- **Anthropic format.** `POST /v1/messages` serves clients such as Claude Code. Their base URL has no `/v1`. [The service's guide](../../../daemon/README.md#anthropic-messages) has the settings and the differences.

An output limit can still cut a reply short, and it then finishes with `length`. [Declared output](../../../daemon/README.md#declared-output) has examples, and [its rules](../../grammar/README.md#schemas) say which parts of a schema are held.

## Limits

- **Text only.** A request with an image is refused.
- **One request at a time.** Others wait in the [service's queue](../../../daemon/README.md#lifetime-and-capacity).
- **No stored responses.** `/v1/responses` does not keep a reply, so `previous_response_id` is refused. Send the whole conversation.
- **Sampling.** `top_p` and `min_p` go from 0 to 1, the presence and frequency penalties from -2 to 2. `top_k` 0 means no limit.
- **No embeddings.** The embeddings address lists no model.
- **One export of the model.** LWIE knows it by its header and refuses a file with a different header, such as another quantization. It accepts a file with the same header and other weights. Only the sums of [step 2](#2-get-the-files) find that.

## Known issues

| What you see | Why, and what to do |
| --- | --- |
| A long prompt cannot be stopped at once | The service notices that a client has left at the first token of the reply |
| A message of a conversation reads all of it again | LWIE keeps one place to go on from, at the end of the last prompt. A new message after tool calls, another conversation in between, or a change in earlier messages can lead back to the start. `--set prefix-snapshots=3` keeps two places more |
| `Install a profile for model fingerprint …` | The first file is not the one of step 2. Check its sum |
| `Multiple profiles match this model fingerprint` | The folder of `LWIE_PROFILE_DIR` holds a copy of the profile. Run `lwie stop`, `unset LWIE_PROFILE_DIR`, and load again |
| `No compatible module for …` | The rest of the message says why, for example that the module targets another chip |
| `Place dflash2 beside the model` in `lwie status` | The draft folder is missing. The model works without it. Repeat step 2 and load again |
| `Open the first file of the model` | The path names the second part. Name the one with `00001` |
| `Slower expert step` in `lwie status` | Other work kept the GPU busy while the model loaded, so LWIE started with a slower form. It tries the faster one again at the end of the load and after each reply, so you usually need to do nothing. If the line stays, close the other GPU work, run `lwie eject qwen4-35b-a3b` and load again |
| A load fails with a message about the draft | A file of the folder is missing or damaged. Repeat step 2, or use `draft=off` |

## Speed and memory

These come from runs through the service on the Mac mini, on 2026-12-28 with the default settings: [the report](../../../benchmarks/results/qwen4-beside-splash/report.md). Each speed is the median of 8 replies of 1,024 tokens, or of 4 at 32,000 tokens. The fan ran at its maximum.

| Figure | Value |
| --- | --- |
| Tokens per second, short prompts | Code 157 to 188, prose 134 to 150 |
| Tokens per second, code after a prompt of 32,000 tokens | 151 |
| Time to the first token, short prompts | 0.11 to 0.14 s |
| Time to the first token, 4,000 and 32,000 tokens | 1.47 and 11.32 s |
| Highest memory of the process | 19.39 GB, at 100,000 tokens |
| Swap | Grew in 4 of 17 processes, by 0.6 MiB at most |
| Time to load the model | Not measured |
| Size of the build folder on a Mac | Not measured |

## What has run

On 2026-12-24, on Linux:

- Steps 2 and 3 as written, with small random files from a local server, and with `.so` for `.dylib`. The check of the sums accepts the right files and refuses others.
- Step 4 up to the load. The service starts, answers `status` and HTTP, and stops. With the chip check replaced in a throwaway build and a model that has the real header's structure but no weights, `--help` shows the module, the profile and the defaults above. The messages of [Known issues](#known-issues) about the profile, the second part and a missing draft folder appeared there too.

On 2026-12-25 the service generated 1,024 tokens for each of four prompts on the Mac mini, with the same tokens as the program of the engine ([QWEN4-45](../../../.agents/investigations/qwen4-45.md)).

The copy of the draft that the engine's tests read on the Mac mini has the sum and size of step 2.

On 2026-12-27, on the Mac mini, with links to the files that were already there:

- Steps 3 and 4: the build, the installation, `--help`, the load, `lwie status`, requests over HTTP with and without a stream, `eject` and `stop`. The console was not opened.
- Requests with `top_k` 0, -1 and 1000, with each penalty, and with a `seed` sent twice, which gave the same reply. The refusal of an image, of a penalty of 3 and of `response_format` JSON, which later versions accept.
- A load with `draft=off` and `memory-ceiling=18000000000` together. The same `seed` gave another reply there than with the defaults.

On 2026-12-29, at `5c0292e3`, 0.58.36-beta:

- On the Mac mini, steps 1 to 4 from start to finish, the console too, with links to the files that were already there. The checkout came from the installation guide.
- On Linux, the downloads of step 2 from the publishers. The three sums matched, and a download that had stopped continued from where it was.

On 2026-12-31, on the Mac mini, at `83c6fef5`, 0.59.24-beta: steps 2 to 4 from start to finish after the installation guide, with step 3 as it is now and links to the files that were already there. No command failed. The three sums matched, the draft was on, and the console and HTTP answered. The tag `v0.59.25-beta` has the same engine, client and service code.

Nobody has run the newer first file of the publisher. On 2026-12-31 its first 11,006,560 bytes, the header, were compared with those of the tested one: they are the same.

# Run and rebuild the comparison with oMLX

[Return to the index](README.md) · [Method](method.md)

Install the benchmark packages as described for the [first study](../omnicoder-m5-pro-v2/reproduce.md#install-the-tools). Run every command from the repository root unless it names another folder.

```sh
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
export PROTO="$PWD/benchmarks/results/omnicoder-omlx-m5-pro/protocol"
export WEIGHTS="$PWD/benchmarks/results/omnicoder-omlx-m5-pro/weights"
```

## Rehearse without a device

```sh
(cd "$PROTO" && "$BENCHPY" -B -m unittest)
```

## Build oMLX and its weights

oMLX needs Python 3.11 to 3.13 and the full Xcode for its kernels. `OMLX` is a new folder outside this repository.

```sh
git clone https://github.com/jundot/omlx "$OMLX/omlx" && git -C "$OMLX/omlx" checkout f3787d13
python3.13 -m venv "$OMLX/venv"
make -C "$OMLX/omlx" install PYTHON="$OMLX/venv/bin/python"
```

The last command must end with `All native custom kernels are available.` Put `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `generation_config.json` of [Tesslate/OmniCoder-9B](https://huggingface.co/Tesslate/OmniCoder-9B) into `$OMLX/models/OmniCoder-9B-8bit`. The programs read the weights by ranges and need 10 GB of disk.

```sh
cd "$OMLX"
venv/bin/python "$WEIGHTS/header.py"
venv/bin/python "$WEIGHTS/convert.py"
venv/bin/python "$WEIGHTS/head.py"
"$WEIGHTS/beside.sh"
```

## Measure on the Mac

`SERIES` is the work folder of the [Qwen3.5 study](../omnicoder-m5-pro-v5/reproduce.md#measure-on-the-mac) after its `build`. `WORK` is a new folder. `prepare` needs the package `tokenizers`, which oMLX's environment has.

```sh
alone() { lockf -kt 0 "/private/tmp/lwie-native-$UID.lock" /usr/bin/caffeinate -i "$@"; }
"$OMLX/venv/bin/python" -B "$PROTO/beside.py" "$WORK" prepare --series "$SERIES" --omlx "$OMLX/venv/bin" \
    --plain "$OMLX/models/OmniCoder-9B-8bit" --mtp "$OMLX/models-mtp/OmniCoder-9B-8bit-mtp"
alone "$BENCHPY" -B "$PROTO/beside.py" "$WORK" build
alone "$BENCHPY" -B "$PROTO/beside.py" "$WORK" pilot
alone "$BENCHPY" -B "$PROTO/beside.py" "$WORK" measure
```

To pause, create the file `$WORK/stop`; the run ends before the next process. Remove it and start `measure` again to continue.

The published values join four sessions of oMLX, and the last one has LWIE. `gather` numbers their rounds, the earliest session first. With one session, give it alone.

```sh
"$BENCHPY" -B "$PROTO/account.py" gather "$JOINED" "$FIRST" "$SECOND" "$THIRD" "$LAST"
```

## Publish and rebuild offline

```sh
export STUDY="$PWD/benchmarks/results/omnicoder-omlx-m5-pro"
"$BENCHPY" -B "$PROTO/account.py" package "$JOINED" "$JOINED/release"
"$BENCHPY" -B "$PROTO/account.py" reproduce "$JOINED/release" /tmp/omnicoder-omlx-m5-pro
rm -rf "$STUDY/data/results" && cp -R "$JOINED/release/results" "$STUDY/data/"
grep -v ' evidence/' "$JOINED/release/SHA256SUMS" > "$STUDY/data/SHA256SUMS"
"$BENCHPY" -B "$PROTO/account.py" report "$STUDY" "$STUDY/report.md"
"$BENCHPY" -B "$PROTO/account.py" readme "$STUDY" README.md
```

`package` leaves out the names of the other programs of the Mac and the folders of the setup. The job files of LWIE keep the path of the work folder. `reproduce` checks every byte of the package and rebuilds the values and charts from its records. The repository takes the results and leaves the records out.

# Verify the two paired optimizations

Read the [results and scope](report.md) first. Use the same checkout for the [benchmark dependencies](../../requirements.txt), controller and evidence. The first check runs on a CPU. A fresh measurement uses the native Apple M5 Pro implementation with one resident OmniCoder-9B Q8_0 and two independent 10,000-token lanes.

## Replay the archive

Run the following from the repository root with Python 3.13. The [archive reader](protocol/archive.py) checks each volume and restores regular files in an empty directory. The [verifier](protocol/qualify_pairs.py) checks the source hashes, two token fixtures, raw output, cache replacement decisions, host policy, visit timing, process order and statistics.

```sh
python3.13 -m venv .build/benchmark-venv
export BENCHPY="$PWD/.build/benchmark-venv/bin/python"
"$BENCHPY" -m pip install -r benchmarks/requirements.txt
export SERIES="$PWD/benchmarks/results/paired-0.0.1"
export PROTO="$SERIES/protocol"
export PYTHONPATH="$PROTO:$PWD/benchmarks"
export REPLAY=$(mktemp -d)
( cd "$SERIES/data" && shasum -a 256 -c SHA256SUMS )
"$BENCHPY" -B -m unittest discover -s "$PROTO"
"$BENCHPY" -B - <<'PY'
import os
from pathlib import Path
from archive import unpack

data = Path(os.environ["SERIES"]) / "data"
out = Path(os.environ["REPLAY"])
unpack(data, out)
for name in ("manifest.json", "visits.csv", "summary.json"):
    if (out / "qualification" / name).read_bytes() != (data / name).read_bytes():
        raise ValueError(f"Published {name} differs from the original")
PY
"$BENCHPY" -B "$PROTO/qualify_pairs.py" verify "$REPLAY"
```

Expect 44 processes, 88 visits and eight matched rounds for each visit type. In the [visit table](data/visits.csv), `trial` selects `qualification/evidence/NN/`. The two rows for a trial refer to the first and second lines of `stdout.jsonl`. Each line contains both sequences. `start.json` and `end.json` record process metadata. `qualification/processes.jsonl` pins each file by digest. The [manifest](data/manifest.json) records the exact controller, harness, model, input and executable identities.

## Prepare a fresh measurement

Use a fresh private directory and the [pinned compute source](protocol/campaign.py). Point `MODEL` at the [verified OmniCoder target](../../omnicoder-mtp.md). The [harness](protocol/paired.rs) is a Cargo example of the compute crate with its default features. Adding a local workspace in the extracted copy isolates its dependency resolution. The harness selects the ordinary two-sequence API.

```sh
export WORK=$(mktemp -d /private/tmp/lwie-pair.XXXXXXXX)
export TARGET=a8eb13d0255e0100f3be0251149dcc1d5dc3f376
export BASE=5f618bdbecd33383d7862dac5c0339b52b2c8852
test "$(git rev-parse "$TARGET^{tree}")" = "$(git rev-parse "$BASE^{tree}")"
mkdir "$WORK/pair-src"
git archive "$TARGET:modules/apple-m5-pro/qwen3.5/compute" | tar -xf - -C "$WORK/pair-src"
mkdir -p "$WORK/pair-src/examples"
cp "$PROTO/paired.rs" "$WORK/pair-src/examples/paired.rs"
printf '\n[workspace]\n' >> "$WORK/pair-src/Cargo.toml"
CARGO_TARGET_DIR="$WORK/pair-target" cargo build --release --locked \
  --manifest-path "$WORK/pair-src/Cargo.toml" --example paired
export BINARY="$WORK/pair-target/release/examples/paired"
ln -s "${MODEL:?Set MODEL to an absolute GGUF path}" "$WORK/model.gguf"
shasum -a 256 "$BINARY" "$WORK/model.gguf"
```

A fresh build records its own executable digest. The [input builder](protocol/inputs.py) originally tokenized a fixed Rust corpus from commit `7dca923cfb1d4f71e8897e10d3e1e8323409f3c5` using the [stock tokenizer](protocol/tokenize.cpp). The two retained token lists reconstruct the exact JSON inputs for this run. Compare the reconstructed hashes with the original manifest.

```sh
"$BENCHPY" -B - <<'PY'
import os
from pathlib import Path
from inputs import REVISION
from tools.validate import digest, read, write

source = Path(os.environ["REPLAY"]) / "qualification"
work = Path(os.environ["WORK"])
cases = {}
for pin in read(source / "manifest.json")["inputs"]:
    path = source / pin["path"]
    dest = work / "source" / "inputs" / (path.stem + ".json")
    write(dest, [int(token) for token in path.read_text().split()], "xb")
    if digest(dest) != pin["json_sha256"]:
        raise ValueError(path.name)
    cases[path.stem] = {"tokens": {"sha256": digest(dest)}}
write(work / "inputs.json", {"source": REVISION, "cases": cases}, "xb")
PY
```

## Run the four configurations

Choose an idle machine on AC power. Give every hardware job the same lock path. These commands create a separate qualification directory in the fresh workspace.

```sh
export LOCK="${LOCK:-/private/tmp/lwie-native-$UID.lock}"
lockf -kt 0 "$LOCK" /usr/bin/caffeinate -i "$BENCHPY" -B \
  "$PROTO/qualify_pairs.py" run "$WORK" "$WORK/model.gguf" "$BINARY" "$WORK/source/inputs"
"$BENCHPY" -B "$PROTO/qualify_pairs.py" verify "$WORK"
```

The controller builds a clean switch environment for each process. The default arm inherits both optimizations directly from the native initializer. Controls disable one or both using `LWIE_FIRST_PROJECTION_CACHE=0` and `LWIE_PAIRED_SAMPLING=0`. The two lanes use recommended sampling with seeds 20261219 and 20261220. Each process runs a fresh request and then resets both lanes and repeats the prompts. Keep every attempt and inspect any stop at its original trial before starting a new experiment.

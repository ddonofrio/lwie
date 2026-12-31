#!/bin/bash
# The folder with the prediction head: links to the converted model, and the head beside it. Run from the folder that holds `models` and `models-mtp`.
set -eu
cd models-mtp/OmniCoder-9B-8bit-mtp
for f in ../../models/OmniCoder-9B-8bit/*; do
    [ "$(basename "$f")" = model.safetensors.index.json ] || ln -sf "$f" .
done
python3 - <<'P'
import json
import struct
index = json.load(open("../../models/OmniCoder-9B-8bit/model.safetensors.index.json"))
with open("model-mtp.safetensors", "rb") as f:
    names = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
index["weight_map"] |= {k: "model-mtp.safetensors" for k in names if k != "__metadata__"}
json.dump(index, open("model.safetensors.index.json", "w"))
P

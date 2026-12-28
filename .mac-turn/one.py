"""One process of `turns ... split` on the testbed: OUT TURNS MODEL SPLIT.json SETTINGS.json"""
import json, sys
from pathlib import Path
from steady_turns import process
from tools import steady

out, turns, model, prompts, settings = sys.argv[1:]
out = Path(out); out.mkdir(parents=True)
with steady.Testbed(out) as bed:
    lines = process(bed, out, "split", [turns, model, prompts, "split-4k,split-32k", "1", "split", settings])
(out / "results.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
for line in lines:
    print(out.name, line["cell"], line["arm"], f"{line['first_seconds']:.3f} s", line["cached_tokens"], "of", line["prompt_tokens"], line["accepted"], line["reasons"], f"{line['process_footprint'] / 1e9:.2f} GB", line["swap"])

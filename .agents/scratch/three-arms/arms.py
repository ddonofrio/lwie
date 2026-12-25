"""`tools.versus` with one more arm and new texts. arms.py MODULE TEXTS REST run ...

`lwie-joined` is LWIE with another build of the module. TEXTS is the file of texts, which the
first Splash that starts makes, because it counts tokens. Every process but the first starts
REST seconds after the one before it ended, because the GPU's clock falls with work and an
engine that starts right after another one is slower.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import texts
from tools import versus

LENGTHS = {"code-4k": 4000, "code-32k": 32000, "code-100k": 100000}

module, file, rest = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), float(sys.argv[3])
drive, slots_in = versus.drive, versus.slots_in
wanted, pool, ended = {}, {}, []


def slots_then_texts(log):
    """Splash answers when the runner reads its slots, and even one with too few of them can count."""
    if not file.exists():
        texts.make(file, wanted)
    return slots_in(log)


class Prompts(texts.Fresh):
    def __getitem__(self, name):
        if not self.pool:
            self.pool.update(json.loads(file.read_text(encoding="utf-8")))
        return super().__getitem__(name)


def with_joined(arm, name, stage, chosen, plan, prompts, args, first):
    if not wanted:
        uses = Counter()
        for own in plan["stages"].values():
            for cell in own["cells"]:
                uses[cell.split(":")[1]] += len(own["processes"])
        wanted.update({key: (tokens, uses[key]) for key, tokens in LENGTHS.items()})
    args.engines.setdefault("lwie-joined", versus.Lwie(argparse.Namespace(**{**vars(args), "module": module}), plan))
    if ended:
        time.sleep(max(0, ended[-1] + rest - time.monotonic()))
    try:
        return drive(arm, name, stage, chosen, plan, Prompts(prompts, pool), args, first)
    finally:
        ended.append(time.monotonic())


versus.drive, versus.slots_in = with_joined, slots_then_texts
sys.exit(versus.main(sys.argv[4:]))

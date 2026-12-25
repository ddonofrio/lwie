"""`tools.versus` with one more arm and new texts. arms.py MODULE TEXTS SECONDS run ...

`lwie-joined` is LWIE with another build of the module. TEXTS is the file of texts, which the
first Splash that starts makes, because it counts tokens. After SECONDS no process of the
stage `four` starts any more.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import texts
from tools import splash, versus

LENGTHS = {"code-4k": 4000, "code-32k": 32000, "code-100k": 100000}

module, file, limit = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), float(sys.argv[3])
began, drive, slots_in = time.monotonic(), versus.drive, versus.slots_in
wanted, pool = {}, {}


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
    if stage == "four" and time.monotonic() - began > limit:
        print("Time is up before", name, flush=True)
        sys.exit(0)
    if not wanted:
        uses = Counter()
        for own in plan["stages"].values():
            for cell in own["cells"]:
                uses[cell.split(":")[1]] += len(own["processes"])
        wanted.update({key: (tokens, uses[key]) for key, tokens in LENGTHS.items()})
    args.engines.setdefault("lwie-joined", versus.Lwie(argparse.Namespace(**{**vars(args), "module": module}), plan))
    return drive(arm, name, stage, chosen, plan, Prompts(prompts, pool), args, first)


def shell(command, ask=splash.shell):
    """The check for other engines matches whole command lines. A shell that only names one is no engine."""
    found = ask(command)
    if not command.startswith("pgrep") or not found:
        return found
    rows = [row for row in found.splitlines() if Path(row.split()[1]).name.lstrip("-") not in ("sh", "bash", "zsh")]
    if ignored := len(found.splitlines()) - len(rows):
        print(ignored, "waiting shells name an engine and are none", flush=True)
    return "\n".join(rows)


splash.shell = shell
versus.drive, versus.slots_in = with_joined, slots_then_texts
sys.exit(versus.main(sys.argv[4:]))

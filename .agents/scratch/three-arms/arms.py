"""`tools.versus` with one more arm, `lwie-rounded`: LWIE with another build of the module. arms.py MODULE SECONDS run ...

After SECONDS no process of the stage `four` starts any more.
"""
import argparse
import sys
import time
from pathlib import Path

from tools import versus

module, limit = Path(sys.argv[1]).resolve(), float(sys.argv[2])
began, drive = time.monotonic(), versus.drive


def with_rounded(arm, name, stage, chosen, plan, prompts, args, first):
    if stage == "four" and time.monotonic() - began > limit:
        print("Time is up before", name, flush=True)
        sys.exit(0)
    args.engines.setdefault("lwie-rounded", versus.Lwie(argparse.Namespace(**{**vars(args), "module": module}), plan))
    return drive(arm, name, stage, chosen, plan, prompts, args, first)


versus.drive = with_rounded
sys.exit(versus.main(sys.argv[3:]))

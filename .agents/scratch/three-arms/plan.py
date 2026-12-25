"""Three arms in an order where each one follows each other one, and itself, equally often, behind a Splash whose visits do not count."""
import itertools
import json
import sys

SPLASH, USUAL, JOINED = "splash", "lwie", "lwie-joined"
FIRST = [SPLASH, USUAL, USUAL, JOINED, JOINED, SPLASH, JOINED, USUAL, SPLASH]
AGAIN = [SPLASH, *FIRST[-2::-1]]  # The same way back, so that a slow drift of the machine cancels


ALONE = [USUAL, JOINED, JOINED, USUAL]  # Behind a discarded LWIE, for a Splash that comes up short of slots


def main(source, target, *alone):
    for order in (FIRST, AGAIN):
        pairs = list(itertools.pairwise([SPLASH, *order]))
        assert len(set(pairs)) == len(pairs) == 9, pairs
    plan = json.load(open(source))
    plan["tokens"] = 128  # Only the first token is timed
    plan["free_disk_gib"] = 0  # By the coordinator, run anyway. The runner still refuses a Splash without 6,614 slots
    four = ["G:code", "D:code-4k"]  # A visit at 4,000 tokens always follows the same short prompt

    def stage(processes, cells):
        return {"processes": processes, "cells": cells, "rounds": 1, "rotate": False}

    plan["stages"] = {
        "discarded": stage([SPLASH], [*four, "D:code-32k"]),
        "long": stage(FIRST, [*four, "D:code-32k", "D:code-100k", *four, *four]),
        "four": stage(AGAIN, four * 3),
    }
    if alone:
        plan["stages"]["discarded"]["processes"] = [USUAL]
        plan["stages"]["long"]["processes"] = plan["stages"]["four"]["processes"] = ALONE * 2
    json.dump(plan, open(target, "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:])

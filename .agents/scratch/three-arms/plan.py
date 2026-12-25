"""Three arms in an order where each one follows each other one, and itself, equally often, behind a Splash whose visits do not count."""
import itertools
import json
import sys

SPLASH, USUAL, ROUNDED = "splash", "lwie", "lwie-rounded"
FIRST = [SPLASH, USUAL, USUAL, ROUNDED, ROUNDED, SPLASH, ROUNDED, USUAL, SPLASH]
AGAIN = [SPLASH, *FIRST[-2::-1]]  # The same way back, so that a slow drift of the machine cancels


def main(source, target):
    for order in (FIRST, AGAIN):
        pairs = list(itertools.pairwise([SPLASH, *order]))
        assert len(set(pairs)) == len(pairs) == 9, pairs
    plan = json.load(open(source))
    plan["tokens"] = 128  # Only the first token is timed
    four = ["G:code", "D:code-4k"]  # A visit at 4,000 tokens always follows the same short prompt

    def stage(processes, cells):
        return {"processes": processes, "cells": cells, "rounds": 1, "rotate": False}

    plan["stages"] = {
        "discarded": stage([SPLASH], [*four, "D:code-32k"]),
        "long": stage(FIRST, [*four, "D:code-32k", "D:code-100k", *four, *four]),
        "four": stage(AGAIN, four * 3),
    }
    json.dump(plan, open(target, "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:])

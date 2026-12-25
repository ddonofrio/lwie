"""Score short lists of tokens for the draft on the records of the loop's replay.

A run of the draft can score the lowest token IDs and a list of the tokens that
the text suggests, in place of a range that holds them all. For each first range
and number of allowed misses, this tool writes the guesses that would be left and
an arm with the time that the run saves. The replay then scores the arms. See
.agents/investigations/qwen4-62.md for the records and the commands.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

SPECIAL, VOCABULARY = 248_000, 248_320
WIDER = 95_744  # The second range with a list, and Splash's first one
RANGES = (WIDER, 148_288, VOCABULARY)
BEFORE = 64  # Tokens of the text that choose Splash's range
RECENT = 32  # Tokens of the text whose misses choose the range of a list
LEVELS, CANDIDATES, BEST = 7, 16, 20
NEVER = -1
NO_SCORE = 65535
FLATTER = 0.75  # What the loop multiplies the draft's scores by when sampling
# Milliseconds of a run by the tokens it scores, from the first `draft time` on the Mac mini
TIMED = ((16_384, 1.765), (WIDER, 2.327), (VOCABULARY, 3.414))
LIST_WITH_ALL = 0.03  # What the list adds to a run over the whole head
SHARES = (1, 0.85)  # Of the time saved in a run, what a cycle gets shorter
# The chance of being kept that a guess needs, by its row, from cycles of the Mac mini
FLOORS = (0.2712, 0.3, 0.1764, 0.1548, 0.1044, 0.0816, 0.0648, 0.288, 0.0732, 0.0948, 0.0504, 0.0852, 0.0708, 0.0564,
          0.054)
MOST_ROWS = 8


def splash_range(text):
    """The first range that holds the last tokens of a text, without the special ones."""
    recent = text[-BEFORE:]
    highest = recent[recent < SPECIAL].max(initial=0)
    return next(size for size in RANGES if highest < size)


def lists(tokens, first, starts, best, lowest, misses):
    """Which tokens a run scores at each start, and whether the first range lacked the last token.

    `best` has the target's best tokens after each start. The table of the device
    holds 4,096 tokens and lets the oldest go. The recorded replies stay below that.
    """
    seen = np.zeros(VOCABULARY, dtype=bool)
    seen[tokens[:first]] = True
    ranges = (lowest, WIDER)
    missed = [[], []]
    for start in range(starts):
        token = tokens[first + start - 1]
        for size, past in zip(ranges, missed):
            past.append(not (token < size or token >= SPECIAL or seen[token]))
        seen[token] = True
        if start:
            seen[best[start - 1]] = True
        size = next((size for size, past in zip(ranges, missed) if sum(past[-RECENT:]) <= misses), VOCABULARY)
        scored = seen.copy()
        scored[:size] = scored[SPECIAL:] = True
        yield scored, missed[0][-1]


def run_time(tokens, listed, timed=TIMED):
    """Milliseconds of a run, on the line between the timed ranges."""
    if tokens > SPECIAL:
        return timed[-1][1] + LIST_WITH_ALL * listed
    (few, short), (many, long) = timed[:2]
    # The timed ranges had the special tokens beside them.
    return long + (tokens - many - (VOCABULARY - SPECIAL)) * (long - short) / (many - few)


def score(record, out, draft, source, lowest, misses, timed):
    description = json.loads((record / "record.json").read_text())
    out.mkdir(parents=True)
    shapes = {f"{size}_{most}": (size, most) for size, most in product(lowest, misses)}
    saved, wide, lacked = ({name: [] for name in shapes} for _ in range(3))
    for text in description["texts"]:
        name, first, starts = text["name"], text["first"], text["starts"]
        tokens = np.fromfile(record / f"{name}.tokens.u32", "<u4").astype(int)
        best = np.fromfile(record / f"{name}.{source}.ids.u32", "<u4").reshape(-1, BEST)
        ids = np.fromfile(record / f"{name}.{draft}.ids.u32", "<u4").reshape(starts, LEVELS, CANDIDATES)
        scores = np.fromfile(record / f"{name}.{draft}.scores.u16", "<u2").reshape(starts, LEVELS, CANDIDATES, CANDIDATES)
        if description["temperature"]:
            scores = np.where(scores == NO_SCORE, scores, np.round(scores * FLATTER)).astype("<u2")
        for part in ("tokens.u32", "target.ids.u32", "target.odds.f32"):
            (out / f"{name}.{part}").write_bytes((record / f"{name}.{part}").read_bytes())
        ids.tofile(out / f"{name}.ranges.ids.u32")
        scores.tofile(out / f"{name}.ranges.scores.u16")
        sizes = [splash_range(tokens[:first + start]) for start in range(starts)]
        today = np.mean([run_time(size + (VOCABULARY - SPECIAL) * (size < SPECIAL), False, timed) for size in sizes])
        for shape, (size, most) in shapes.items():
            left, times, counts, misses_of_first = np.empty_like(scores), [], [], []
            for start, (scored, miss) in enumerate(lists(tokens, first, starts, best, size, most)):
                left[start] = np.where(scored[ids[start]][:, None, :], scores[start], NO_SCORE)
                counts.append(scored.sum())
                times.append(run_time(counts[-1], True, timed))
                misses_of_first.append(miss)
            ids.tofile(out / f"{name}.{shape}.ids.u32")
            left.tofile(out / f"{name}.{shape}.scores.u16")
            saved[shape].append(np.mean(times) - today)
            wide[shape].append(np.mean(np.array(counts) > 95_000))
            lacked[shape].append(np.mean(misses_of_first))
    description |= {"drafts": ["ranges", *shapes], "block": False}
    (out / "record.json").write_text(json.dumps(description))
    arms = [{"name": "Splash's ranges", "draft": "ranges", "rows": FLOORS, "most": MOST_ROWS}]
    for (shape, (size, most)), share in product(shapes.items(), SHARES):
        title = (f"lowest {size}, {most} missed, {share:.0%} of the time saved "
                 f"({np.mean(wide[shape]):.0%} on a wider range, {np.mean(lacked[shape]):.1%} lacked)")
        arms.append({"name": title, "draft": shape, "rows": FLOORS, "most": MOST_ROWS,
                     "more": round(float(np.mean(saved[shape])) * share, 4)})
    (out / "arms.json").write_text(json.dumps(arms, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path, help="a folder of the replay's records")
    parser.add_argument("out", type=Path, help="a new folder for the record of the lists and arms.json")
    parser.add_argument("--draft", default="incoai")
    parser.add_argument("--best", default="target", choices=("target", "block"),
                        help="whose best 20 tokens enter the list; block where the record lacks the target's")
    parser.add_argument("--lowest", type=int, nargs="+", default=[8192, 16_384, 24_576, 32_768])
    parser.add_argument("--misses", type=int, nargs="+", default=[1])
    parser.add_argument("--timed", type=float, nargs=6, metavar=("TOKENS", "MS") * 3,
                        help="three timed runs: a first range with a list, Splash's first range and all tokens")
    options = parser.parse_args()
    timed = tuple(zip(options.timed[::2], options.timed[1::2])) if options.timed else TIMED
    score(options.record, options.out, options.draft, options.best, options.lowest, options.misses, timed)


if __name__ == "__main__":
    main()

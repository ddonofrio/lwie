"""Applies the rule of README.md, which was written before the run, to the tables of turn.py."""
import json, sys
from pathlib import Path

ROWS = {"list": 2.70, "ranges": 3.10}   # Rows of the block in a cycle: its tokens, by the replay
LIMIT = {"list": 0.20, "ranges": 0.23}  # ms a cycle that the block may add and still leave 1%
HOST = 0.04                             # ms for the host to score 16 candidates, as the draft's links take
NOISE = 0.05                            # ms that the draft may differ from itself
ERRORS = 1.96
NAMES = {"list": "sampled", "ranges": "temperature 0"}


def read(path):
    """{(draft, arm): {rows: (mean ms more than the draft, standard error, median ms)}}"""
    found = {}
    for line in path.read_text().splitlines():
        cells = line.split("\t")
        if len(cells) == 9 and cells[1].isdigit():
            draft, rows, arm, _, _, median, _, mean, error = cells
            found.setdefault((draft, arm), {})[int(rows)] = (float(mean), float(error), float(median))
    return found


def at(points, rows):
    """The mean and the error at `rows`, on the line between the timed neighbors."""
    low = max(own for own in points if own <= rows)
    high = min(own for own in points if own >= rows)
    share = (rows - low) / (high - low) if high > low else 0.0
    mean = points[low][0] * (1 - share) + points[high][0] * share
    return mean, ((points[low][1] * (1 - share)) ** 2 + (points[high][1] * share) ** 2) ** 0.5


def accepted(out):
    for line in range(4):
        for label in (f"text-{line}", f"text-{line}-again"):
            verdict = out / f"{label}.verdict.json"
            if verdict.exists() and json.loads(verdict.read_text())["accepted"] and (table := read(out / f"{label}.tsv")):
                yield line, table
                break


def mean(texts, draft, arm):
    """Over the texts. The error is the larger one of that inside them and that between them."""
    points = [at(texts[line][draft, arm], ROWS[draft]) for line in texts]
    middle = sum(one for one, _ in points) / len(points)
    inside = sum(error ** 2 for _, error in points) ** 0.5 / len(points)
    between = (sum((one - middle) ** 2 for one, _ in points) / max(1, len(points) - 1) / len(points)) ** 0.5
    return middle, max(inside, between)


def main(out):
    texts = dict(accepted(Path(out)))
    if len(texts) < 4:
        print(f"NO ANSWER: only {len(texts)} of 4 texts were accepted")
        return
    answers = []
    for draft in ROWS:
        arms = [arm for own, arm in texts[0] if own == draft and arm not in ("draft", "draft again", "block")]
        print(f"\n{NAMES[draft]}, {ROWS[draft]} rows, ms more than the draft alone")
        for arm in ["draft again", "block", *arms]:
            print("  {:<20}{:7.3f} +- {:.3f}".format(arm, *mean(texts, draft, arm)))
        # Two texts choose the place and the other two give its figure.
        best = min(arms, key=lambda arm: mean({line: texts[line] for line in (0, 1)}, draft, arm)[0])
        more, error = mean({line: texts[line] for line in (2, 3)}, draft, best)
        drift = mean(texts, draft, "draft again")[0]
        low, high = (more + HOST + side * ERRORS * error for side in (-1, 1))
        if abs(drift) > NOISE:
            answer = "NO ANSWER"
            print(f"  the draft differs from itself by {drift:.3f} ms")
        else:
            answer = "BUILD" if more + HOST <= LIMIT[draft] else "CLOSE"
        print(f"  best place: {best}. A cycle gets {more + HOST:.3f} ms longer ({low:.3f} to {high:.3f}), the limit is {LIMIT[draft]}: {answer}")
        answers.append(answer)
    if "BUILD" in answers:
        print("\nANSWER: build it" + (", for sampled requests only" if answers[1] != "BUILD" else "" if answers[0] == "BUILD" else ", for temperature 0 only"))
    elif "NO ANSWER" in answers:
        print("\nANSWER: none, run again")
    else:
        print("\nANSWER: close issue 144")


if __name__ == "__main__":
    main(sys.argv[1])

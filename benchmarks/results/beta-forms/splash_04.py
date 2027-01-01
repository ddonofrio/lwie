"""Where the replies of SPLASH-04's requests part: splash_04.py FOLDER. Each reply stands beside those of the other arms and
beside the plain reply of 23 December (`splash-04-plain.json`)."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("drafted-auto", "plain-auto", "drafted-off", "plain-off", "plain-from")


def replies(path):
    first, *rest = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    return first["settings"], rest


def part(one, other):
    at = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))
    return "equal" if one == other else at


def main(folder):
    before = json.loads((HERE / "splash-04-plain.json").read_text())
    for kind, old in before.items():
        found = {}
        for arm in ARMS:
            for name in (f"splash-04-{kind}-{arm}", f"splash-04-{kind}-{arm}-again"):
                if (folder / f"{name}.verdict.json").exists():
                    found[arm] = replies(folder / f"{name}.txt")
        for arm, (settings, rows) in found.items():
            if len(rows) != 2 * len(old):
                raise SystemExit(f"{kind} {arm}: {len(rows)} replies")
            for i, row in enumerate(rows):
                beside = {other: part(row["ids"], found[other][1][i]["ids"]) for other in found if other != arm}
                passes = row["stats"].get("speculation", {}).get("passes")
                print("SPLASH04", kind, arm, settings["attention_matrix"], row["visit"], f"request={row['request']}",
                      f"tokens={len(row['ids'])}", f"beside_december={part(row['ids'], old[row['request']])}", beside,
                      f"ms={row['elapsed_ns'] / 1e6:.0f}", f"passes={passes}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

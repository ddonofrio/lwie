"""Judge each reply of LWIE that parts from the one of llama.cpp: judge.py WORK TEACHER MODEL OUT.json, after `publish.py gather`.

TEACHER is teacher.cpp, built with the library of the pinned llama.cpp. It calculates the logits after the shared text, one
sequence alone. A place passes when the two tokens are its two first choices and their logits differ by at most 0.25.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cases import CASES, LWIE, rounds
from tools.validate import read, write

MARGIN = 0.25


def verdict(row, stock, own):
    """The two logits, their difference and the verdict, from the logits of one position."""
    order = [int(i) for i in np.argsort(-row, kind="stable")[:4]]
    difference = abs(float(row[stock]) - float(row[own]))
    return dict(llama_cpp=stock, lwie=own, llama_cpp_logit=float(row[stock]), lwie_logit=float(row[own]), difference=difference,
                order=[[i, float(row[i])] for i in order], passes=set(order[:2]) == {stock, own} and difference <= MARGIN)


def logits(work, teacher, model, prompt, shared):
    """The logits after the prompt and the shared text. The program does not read the last ID."""
    ids, out = work / "judge.json", work / "judge.f32"
    write(ids, [*prompt, *shared, 0])
    subprocess.run([teacher, model, ids, str(len(prompt)), out], check=True, stderr=subprocess.DEVNULL)
    row = np.fromfile(out, dtype="<f4").reshape(len(shared) + 1, -1)[-1].copy()
    ids.unlink(), out.unlink()
    return row


def replies(work, i, case, arm):
    """The prompts of an accepted process and the replies to its first request, or first requests at once."""
    folder = sorted((work / "runs").glob(f"{i}-{case.name}-{arm}-[0-9]"))[-1]  # the last attempt is the accepted one
    first = json.loads((folder / "stdout.jsonl").read_text().splitlines()[0])
    return read(folder / "job.json")["input_files"], [out["ids"] for out in first["outputs"]]


def places(work):
    """Each place where a reply of LWIE parts from the first round of llama.cpp, and the rounds in which it does."""
    found = {}
    for case in CASES:
        stock = replies(work, 1, case, case.arms[0])[1]
        for arm in (a for a in case.arms if a.startswith(LWIE)):
            for i in range(1, rounds(arm) + 1):
                files, own = replies(work, i, case, arm)
                for n, (theirs, ours) in enumerate(zip(stock, own, strict=True)):
                    at = next((k for k, (a, b) in enumerate(zip(theirs, ours)) if a != b), None)
                    if at is not None:
                        found.setdefault((case.name, arm, n + 1, at, theirs[at], ours[at]), dict(file=files[n], shared=theirs[:at], rounds=[]))["rounds"].append(i)
    return found


def main(work, teacher, model, out):
    work, rows = Path(work), []
    for (case, arm, request, at, stock, own), place in places(work).items():
        row = logits(work, teacher, model, read(work / place["file"]), place["shared"])
        rows.append(dict(case=case, arm=arm, request=request, rounds=place["rounds"], token=at, **verdict(row, stock, own)))
        print(rows[-1], flush=True)
    write(Path(out), rows)


if __name__ == "__main__":
    main(*sys.argv[1:])

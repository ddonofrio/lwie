"""Issue 311: does the FP16 matrix reader of Qwen3.5 lose fidelity?

    reader_fidelity.py score FOLDER END CONTEXT NAME TABLE   the dumps of one window: llama.f32, split.f32, matrix.f32
    reader_fidelity.py report TABLE...

llama.cpp's logits of the same model file are the reference. The rule, fixed before the run: at each context, over all
texts, the difference of the matrix reader from the split one is taken position by position, with 95% intervals from
runs of 64 neighboring positions. The reader loses fidelity at a context where the interval of a count lies wholly on
the worse side. The counts are those of the Qwen4 runs, first choice and overlap of the odds, with the log odds of the
true next token beside them.
"""

import json
import multiprocessing
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fidelity import log_softmax, score  # noqa: E402

RUN, DRAWS = 64, 4000
COUNTS = ("same_top", "overlap", "next")
ARMS = ("split", "matrix")


def position(at):
    rows = {arm: np.asarray(dump[at]) for arm, dump in one.dumps.items()}
    line = {arm: {"next": float(log_softmax(row)[one.following[at]]), "top": int(row.argmax())} for arm, row in rows.items()}
    for arm in ARMS:
        line[arm] |= score(rows["llama"], rows[arm])
    return line | {"between": score(rows["split"], rows["matrix"])}


def one(folder, end, context, name, table):
    folder = Path(folder)
    one.following = json.loads((folder / "ids.json").read_text())[int(context):]
    dumps = {arm: np.memmap(folder / f"{arm}.f32", dtype="<f4", mode="r").reshape(len(one.following), -1) for arm in ("llama", *ARMS)}
    words = min(dump.shape[1] for dump in dumps.values())
    one.dumps = {arm: dump[:, :words] for arm, dump in dumps.items()}
    with multiprocessing.get_context("fork").Pool() as pool, open(table, "a") as out:
        for at, line in enumerate(pool.imap(position, range(len(one.following)), 16)):
            out.write(json.dumps({"text": name, "end": int(end), "context": int(context), "at": at} | line) + "\n")


def interval(values):
    """Of the mean of runs, 95%."""
    runs = values.reshape(-1, RUN).mean(1)
    draws = np.random.default_rng(1).integers(len(runs), size=(DRAWS, len(runs)))
    return np.percentile(runs[draws].mean(1), [2.5, 97.5])


def report(*tables):
    lines = [json.loads(line) for table in tables for line in open(table)]
    worse = []
    for context in sorted({line["context"] for line in lines}):
        these = sorted((line for line in lines if line["context"] == context), key=lambda line: (line["text"], line["end"], line["at"]))
        windows = Counter((line["text"], line["end"]) for line in these)
        assert len({(line["text"], line["end"], line["at"]) for line in these}) == len(these), "a window is repeated"
        assert set(windows.values()) <= {512, 1024}, "a window is cut"
        for kind in ("all", *sorted({line["text"] for line in these})):
            some = [line for line in these if kind in ("all", line["text"])]
            print(f"\n{context} tokens, {kind}, {len(some)} positions, readers agree on the first choice at "
                  f"{100 * np.mean([line['between']['same_top'] for line in some]):.2f}%")
            for count in COUNTS:
                split, matrix = (np.array([float(line[arm][count]) for line in some]) for arm in ARMS)
                low, high = interval(matrix - split)
                scale, unit = (1, "nats") if count == "next" else (100, "points")
                own = f", llama.cpp {np.mean([line['llama']['next'] for line in some]):.4f}" if count == "next" else ""
                print(f"  {count:8} split {scale * split.mean():.4f}, matrix {scale * matrix.mean():.4f}{own}, "
                      f"difference {scale * (matrix - split).mean():+.4f} ({scale * low:+.4f} to {scale * high:+.4f}) {unit}")
                if kind == "all" and high < 0:
                    worse.append(f"{count} at {context}")
    print("\nVERDICT", "worse: " + ", ".join(worse) if worse else "no measurable loss")


if __name__ == "__main__":
    {"score": one, "report": report}[sys.argv[1]](*sys.argv[2:])

"""The starting condition of every measured process and the record of how it ran.

`tools/steady.py` holds this Mac at one speed. It gives the schedule three calls. `before(label)` waits for
the starting condition, `during(label)` samples the machine beside the process, and the run that it yields
judges the timed intervals. Its files go to WORK/conditions, under the label.
"""

from tools.metrics import require
from tools.validate import HOME, digest, read, write

FILES = ("steady.py", "steady.c")
# Seconds to wait for the starting condition. Work of macOS itself can take several minutes.
SETTLE = 1800


def tool(work):
    from tools import steady

    return steady.Testbed(work / "conditions", settle=SETTLE)


def rule():
    """The exact tool of this checkout, which holds every limit."""
    require(all((HOME / "tools" / name).is_file() for name in FILES),
            "Install the measuring rule of this Mac before the first measured process")
    return {name: digest(HOME / "tools" / name) for name in FILES}


def freeze(work, found):
    """Keep one rule for the whole series."""
    path = work / "conditions.json"
    if path.exists():
        require(read(path) == found, "The rule of the processes already measured")
    else:
        write(path, found, "xb")


def verdicts(run, pair):
    """Judge the timed interval of each request that produced an output."""
    return {row["visit"]: run.verdict([(row["batch_start_ns"], row["batch_end_ns"])])
            for row in pair if row["status"] in ("completed", "mismatch")}

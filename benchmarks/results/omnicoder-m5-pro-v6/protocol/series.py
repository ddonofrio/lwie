"""Measure the fifth study with the runner of the fourth: series.py WORK, after `battery.py WORK build`. It resumes."""

import subprocess
import sys
import time
from pathlib import Path

from cases import schedule  # first, so that the runner takes this study's cases
import battery

wait = battery.room


def room(work, case, until=60):
    """The usual wait for free memory. That count leaves out the files that macOS keeps as active cache, so after a minute that cache is dropped. This comes before the wait for a cool GPU."""
    need = 9527501120 + case.lanes * (case.capacity * 32768 + 52690944) + battery.EXTRA_BYTES
    end = time.monotonic() + until
    while (short := need > battery.capabilities()["available"]) and time.monotonic() < end:
        time.sleep(5)
    if short:
        subprocess.run(["sudo", "-n", "purge"], check=True)
        print("dropped the file cache", end=" ", flush=True)
    wait(work, case)


if __name__ == "__main__":
    battery.room = room
    battery.measure(Path(sys.argv[1]).resolve(), schedule())

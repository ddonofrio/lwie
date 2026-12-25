"""The starting condition of every measured process and the record of how it ran.

The rule for this Mac is not written yet. `tool()` is the only place that has to change when it is.
"""

from contextlib import contextmanager

from tools.metrics import require
from tools.validate import read, write


class Conditions:
    """What the schedule needs from a measuring tool."""

    def before(self, label):
        """Wait until the machine meets the starting condition. Return the record of that wait."""
        raise NotImplementedError

    @contextmanager
    def during(self, folder):
        """Sample the machine beside the process and leave the samples in `folder`."""
        raise NotImplementedError

    def verdict(self, folder):
        """Name the broken rule, or return None."""
        raise NotImplementedError

    def describe(self):
        """The rule and its limits, frozen beside the manifests."""
        raise NotImplementedError


def tool():
    raise ValueError("Install the measuring rule of this Mac before the first measured process")


def freeze(work, conditions):
    """Keep one rule for the whole series."""
    path = work / "conditions.json"
    rule = conditions.describe()
    if path.exists():
        require(read(path) == rule, "The rule of the processes already measured")
    else:
        write(path, rule, "xb")

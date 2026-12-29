"""What the fourth study measures, and in which order."""

from dataclasses import dataclass
from pathlib import Path
import sys

SERIES = Path(__file__).resolve().parents[1]
BASE = SERIES.parent / "omnicoder-m5-pro-v2"
for folder in (BASE / "protocol", BASE.parents[1]):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

STOCK, STOCK_MTP, LWIE, LWIE_MTP, DEFAULT = "llama", "llama-mtp", "lwie", "lwie-mtp", "lwie-default"
PLAIN, MTP = (STOCK, LWIE), (STOCK_MTP, LWIE_MTP)
ROUNDS = 2
TRIES = 3
OUTPUT = 1024
LONG = 125_000
# The input lengths whose processes also serve a second request without a pause.
TWICE = (10_000, 110_000)


@dataclass(frozen=True)
class Case:
    group: str
    kind: str
    tokens: int
    lanes: int
    capacity: int
    arms: tuple

    @property
    def name(self):
        return f"{self.group}-{self.kind}-{self.tokens}-x{self.lanes}"

    @property
    def single(self):
        """One request through the ordinary adapters. The other cases use the drivers of several requests."""
        return self.group in ("sweep", "text", "long")

    def visits(self, arm):
        return 2 if self.group == "sweep" and self.tokens in TWICE and arm != DEFAULT else 1


CASES = (
    *(Case("sweep", "code", n, 1, 131_072, (*PLAIN, *MTP, DEFAULT)) for n in range(10_000, 110_001, 10_000)),
    *(Case("text", kind, 10_000, 1, 131_072, (*MTP, DEFAULT)) for kind in ("prose", "conversation")),
    *(Case("pair", "code", 50_000, n, 51_200, (*PLAIN, *MTP)) for n in (1, 2)),
    *(Case("scale", "code", 10_000, n, 12_288, (*PLAIN, *MTP)) for n in (1, 2, 4, 8)),
    *(Case("prose", "prose", 10_000, n, 12_288, MTP) for n in (2, 4, 8)),
    Case("long", "code", LONG, 1, 131_072, (*PLAIN, *MTP, DEFAULT)),
)
FOUND = {case.name: case for case in CASES}
# A reply that differs here is a fault of the engine and stops the series.
EXACT = ("sweep", "pair", "scale")


def order(index, case, iteration):
    """Each case starts with another arm. The second round mirrors the first."""
    shift = index % len(case.arms)
    turned = case.arms[shift:] + case.arms[:shift]
    return turned if iteration % 2 else turned[::-1]


def schedule():
    return [(iteration, case, arm) for iteration in range(1, ROUNDS + 1)
            for index, case in enumerate(CASES) for arm in order(index, case, iteration)]

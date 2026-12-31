"""What the fifth study measures, and in which order."""

from dataclasses import dataclass
from pathlib import Path
import sys

RESULTS = Path(__file__).resolve().parents[2]
BASE = RESULTS / "omnicoder-m5-pro-v2"
# The runner, its driver of several requests and the first two rounds of llama.cpp are those of the fourth study.
SERIES = RESULTS / "omnicoder-m5-pro-v5"
for folder in (BASE / "protocol", SERIES / "protocol", RESULTS.parent):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

STOCK, STOCK_MTP, LWIE, LWIE_MTP, DEFAULT = "llama", "llama-mtp", "lwie", "lwie-mtp", "lwie-default"
PLAIN, MTP = (STOCK, LWIE), (STOCK_MTP, LWIE_MTP)
ROUNDS = {STOCK: 3, LWIE: 2}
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
    *(Case("sweep", "code", n, 1, 131_072, (*PLAIN, STOCK_MTP, DEFAULT)) for n in range(10_000, 110_001, 10_000)),
    *(Case("text", kind, 10_000, 1, 131_072, (STOCK_MTP, DEFAULT)) for kind in ("prose", "conversation")),
    *(Case("pair", "code", 50_000, n, 51_200, (*PLAIN, *MTP)) for n in (1, 2)),
    *(Case("scale", "code", 10_000, n, 12_288, (*PLAIN, *MTP)) for n in (1, 2, 4, 8)),
    *(Case("prose", "prose", 10_000, n, 12_288, MTP) for n in (2, 4, 8)),
    Case("long", "code", LONG, 1, 131_072, (*PLAIN, STOCK_MTP, DEFAULT)),
)
FOUND = {case.name: case for case in CASES}
# A reply that differs from the stock one is printed and judged afterwards. It does not stop the series.
EXACT = ()


def rounds(arm):
    return ROUNDS[arm.split("-")[0]]


def order(engine, case, iteration):
    """The arms of one engine at a case. LWIE's second round mirrors its first."""
    arms = tuple(arm for arm in case.arms if arm.startswith(engine))
    return arms if iteration % 2 or engine == STOCK else arms[::-1]


def schedule():
    """First the rounds of llama.cpp, then those of LWIE."""
    return [(iteration, case, arm) for engine, most in ROUNDS.items() for iteration in range(1, most + 1)
            for case in CASES for arm in order(engine, case, iteration)]

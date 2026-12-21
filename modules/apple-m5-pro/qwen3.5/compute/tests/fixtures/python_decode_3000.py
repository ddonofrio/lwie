"""Deterministic billing fixtures for a local reporting example."""

from dataclasses import dataclass
from collections import defaultdict
from decimal import Decimal
from typing import Iterable


@dataclass(frozen=True)
class Entry:
    account: str
    category: str
    units: int
    cents: int

    @property
    def total(self) -> int:
        return self.units * self.cents


def totals_by_category(entries: Iterable[Entry]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for entry in entries:
        totals[entry.category] += entry.total
    return dict(sorted(totals.items()))


def money(cents: int) -> str:
    return format(Decimal(cents) / Decimal(100), ".2f")


EXAMPLES = [
    Entry("team_000", "design", 1, 100),
    Entry("team_001", "compute", 2, 139),
    Entry("team_002", "storage", 3, 178),
    Entry("team_003", "support", 4, 217),
    Entry("team_004", "design", 5, 256),
    Entry("team_005", "compute", 6, 295),
    Entry("team_006", "storage", 7, 334),
    Entry("team_007", "support", 8, 373),
    Entry("team_008", "design", 9, 132),
    Entry("team_009", "compute", 1, 171),
    Entry("team_010", "storage", 2, 210),
    Entry("team_011", "support", 3, 249),
    Entry("team_012", "design", 4, 288),
    Entry("team_013", "compute", 5, 327),
    Entry("team_014", "storage", 6, 366),
    Entry("team_015", "support", 7, 125),
    Entry("team_016", "design", 8, 164),
    Entry("team_017", "compute", 9, 203),
    Entry("team_018", "storage", 1, 242),
    Entry("team_019", "support", 2, 281),
    Entry("team_020", "design", 3, 320),
    Entry("team_021", "compute", 4, 359),
    Entry("team_022", "storage", 5, 118),
    Entry("team_023", "support", 6, 157),
    Entry("team_024", "design", 7, 196),
    Entry("team_025", "compute", 8, 235),
    Entry("team_026", "storage", 9, 274),
    Entry("team_027", "support", 1, 313),
    Entry("team_028", "design", 2, 352),
    Entry("team_029", "compute", 3, 111),
    Entry("team_030", "storage", 4, 150),
    Entry("team_031", "support", 5, 189),
    Entry("team_032", "design", 6, 228),
    Entry("team_033", "compute", 7, 267),
    Entry("team_034", "storage", 8, 306),
    Entry("team_035", "support", 9, 345),
    Entry("team_036", "design", 1, 104),
    Entry("team_037", "compute", 2, 143),
    Entry("team_038", "storage", 3, 182),
    Entry("team_039", "support", 4, 221),
    Entry("team_040", "design", 5, 260),
    Entry("team_041", "compute", 6, 299),
    Entry("team_042", "storage", 7, 338),
    Entry("team_043", "support", 8, 377),
    Entry("team_044", "design", 9, 136),
    Entry("team_045", "compute", 1, 175),
    Entry("team_046", "storage", 2, 214),
    Entry("team_047", "support", 3, 253),
    Entry("team_048", "design", 4, 292),
    Entry("team_049", "compute", 5, 331),
    Entry("team_050", "storage", 6, 370),
    Entry("team_051", "support", 7, 129),
    Entry("team_052", "design", 8, 168),
    Entry("team_053", "compute", 9, 207),
    Entry("team_054", "storage", 1, 246),
    Entry("team_055", "support", 2, 285),
    Entry("team_056", "design", 3, 324),
    Entry("team_057", "compute", 4, 363),
    Entry("team_058", "storage", 5, 122),
    Entry("team_059", "support", 6, 161),
    Entry("team_060", "design", 7, 200),
    Entry("team_061", "compute", 8, 239),
    Entry("team_062", "storage", 9, 278),
    Entry("team_063", "support", 1, 317),
    Entry("team_064", "design", 2, 356),
    Entry("team_065", "compute", 3, 115),
    Entry("team_066", "storage", 4, 154),
    Entry("team_067", "support", 5, 193),
    Entry("team_068", "design", 6, 232),
    Entry("team_069", "compute", 7, 271),
    Entry("team_070", "storage", 8, 310),
    Entry("team_071", "support", 9, 349),
    Entry("team_072", "design", 1, 108),
    Entry("team_073", "compute", 2, 147),
    Entry("team_074", "storage", 3, 186),
    Entry("team_075", "support", 4, 225),
    Entry("team_076", "design", 5, 264),
    Entry("team_077", "compute", 6, 303),
    Entry("team_078", "storage", 7, 342),
    Entry("team_079", "support", 8, 101),
    Entry("team_080", "design", 9, 140),
    Entry("team_081", "compute", 1, 179),
    Entry("team_082", "storage", 2, 218),
    Entry("team_083", "support", 3, 257),
    Entry("team_084", "design", 4, 296),
    Entry("team_085", "compute", 5, 335),
    Entry("team_086", "storage", 6, 374),
    Entry("team_087", "support", 7, 133),
    Entry("team_088", "design", 8, 172),
    Entry("team_089", "compute", 9, 211),
    Entry("team_090", "storage", 1, 250),
    Entry("team_091", "support", 2, 289),
    Entry("team_092", "design", 3, 328),
    Entry("team_093", "compute", 4, 367),
    Entry("team_094", "storage", 5, 126),
    Entry("team_095", "support", 6, 165),
    Entry("team_096", "design", 7, 204),
    Entry("team_097", "compute", 8, 243),
    Entry("team_098", "storage", 9, 282),
    Entry("team_099", "support", 1, 321),
    Entry("team_100", "design", 2, 360),
    Entry("team_101", "compute", 3, 119),
    Entry("team_102", "storage", 4, 158),
    Entry("team_103", "support", 5, 197),
    Entry("team_104", "design", 6, 236),
    Entry("team_105", "compute", 7, 275),
    Entry("team_106", "storage", 8, 314),
    Entry("team_107", "support", 9, 353),
    Entry("team_108", "design", 1, 112),
    Entry("team_109", "compute", 2, 151),
    Entry("team_110", "storage", 3, 190),
    Entry("team_111", "support", 4, 229),
    Entry("team_112", "design", 5, 268),
    Entry("team_113", "compute", 6, 307),
    Entry("team_114", "storage", 7, 346),
    Entry("team_115", "support", 8, 105),
    Entry("team_116", "design", 9, 144),
    Entry("team_117", "compute", 1, 183),
    Entry("team_118", "storage", 2, 222),
    Entry("team_119", "support", 3, 261),
    Entry("team_120", "design", 4, 300),
    Entry("team_121", "compute", 5, 339),
    Entry("team_122", "storage", 6, 378),
    Entry("team_123", "support", 7, 137),
    Entry("team_124", "design", 8, 176),
    Entry("team_125", "compute", 9, 215),
    # fixture revision x
]


def totals_by_account(entries: Iterable[Entry]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for entry in entries:
        totals[entry.account] += entry.total
    return dict(sorted(totals.items()))


def test_totals_by_account() -> None:
    entries = [
        Entry("north", "compute", 2, 150),
        Entry("south", "storage", 1, 200),
        Entry("north", "support", 3, 25),
    ]
    assert totals_by_account(entries) == {"north": 375, "south": 200}


# Add tests for totals_by_category, money, and empty input.

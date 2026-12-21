"""Offline checks for the one-round descriptive event plan."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from series import SHORT_SCOPE, check_coverage, load_short_plan, short_events
from shapes import ARMS, PAIR, SCALE, cases_for
from tools.validate import digest, read, write


def manifest(shape):
    return dict(cases=cases_for(shape), synthetic=False,
                engines={arm: dict(unsupported={}) for arm in ARMS},
                protocol=dict(repetitions=1, default_check=None, rest_s=5,
                              aa_blocks=1, warmups=1, visits=["first", "reset"]))


class ShortSeries(unittest.TestCase):
    def test_exact_one_round_and_no_control_phases(self):
        for shape, count in ((PAIR, 8), (SCALE, 16)):
            m = manifest(shape)
            events = short_events(m)
            self.assertEqual(len(events), count)
            cells = [(e["case_id"], e["engine"]) for e in events.values()]
            self.assertEqual(cells, [(case["case_id"], arm) for case in m["cases"] for arm in ARMS])
            self.assertEqual({(e["phase"], e["iteration"], e["warmup"]) for e in events.values()},
                             {("measure", 1, False)})
            self.assertEqual(len({e["pair_id"] for e in events.values()}), len(shape.counts))

    def test_refuses_a_mixed_or_repeated_schedule(self):
        for key, value in (("repetitions", 2), ("rest_s", 30), ("default_check", "one"),
                           ("aa_blocks", 0), ("warmups", 0), ("visits", ["first"])):
            m = manifest(PAIR)
            m["protocol"][key] = value
            with self.assertRaisesRegex(ValueError, "descriptive protocol"):
                short_events(m)

    def test_frozen_plan_records_parent_cut_and_checks_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent.json"
            write(parent, {"experiment_id": "m5-omnicoder-v2"})
            cut = root / "parent-cut.json"
            write(cut, dict(scope=SHORT_SCOPE, manifest=digest(parent), visits=48,
                            at="2026-12-21T12:00:00Z"))
            path = root / "child"
            path.mkdir()
            b = SimpleNamespace(root=path, m=manifest(PAIR), sha="child")
            load_short_plan(root, b, create=True)
            plan = path / "short-plan.json"
            stored = read(plan)
            self.assertEqual(stored["parent_cut_sha256"], digest(cut))
            self.assertEqual(list(b.events.values()), stored["events"])
            load_short_plan(root, b)
            changed = deepcopy(stored)
            changed["events"][0]["phase"] = "aa"
            write(plan, changed)
            with self.assertRaisesRegex(ValueError, "frozen descriptive"):
                load_short_plan(root, b)

    def test_coverage_requires_one_real_pair_per_arm_and_cell(self):
        events = short_events(manifest(PAIR))
        rows = [dict(e, visit=visit, status="completed", excluded=False)
                for e in events.values() for visit in ("first", "reset")]
        visits = check_coverage(events, rows)
        self.assertEqual(len(visits), 16)
        for bad in (
            rows[:-1], [*rows[:-1], rows[0]],
            [dict(rows[0], excluded=True), *rows[1:]],
            [dict(rows[0], iteration=2), *rows[1:]],
            [dict(rows[0], phase="warmup"), *rows[1:]],
            [dict(rows[0], engine="lwie"), *rows[1:]],
        ):
            with self.assertRaisesRegex(ValueError, "descriptive coverage"):
                check_coverage(events, bad)


if __name__ == "__main__":
    unittest.main()

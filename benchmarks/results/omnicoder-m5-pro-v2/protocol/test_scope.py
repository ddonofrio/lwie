"""Check the publication scope separately from raw measurement evidence."""

import unittest
from types import SimpleNamespace

from scope import INDIVIDUAL, PARALLEL, published, panels, select_mode
from tools.validate import HOME, read


class ScopeTests(unittest.TestCase):
    def test_view_and_raw_contract(self):
        original = read(HOME / "schemas/figures-v1.json")
        bundle = SimpleNamespace(figures=original)
        visible = published(bundle)
        self.assertEqual(len(bundle.figures["figures"]), 11)
        self.assertEqual(len(visible.figures["figures"]), 12)
        numbers = {s["number"] for s in visible.figures["figures"]}
        self.assertEqual(numbers, {1, 3, 4, 6, 8, 10, 11})
        self.assertEqual(INDIVIDUAL, numbers)
        self.assertEqual(PARALLEL, {2, 5, 7})
        self.assertEqual(numbers | PARALLEL, set(range(1, 12)) - {9})
        self.assertEqual(original, read(HOME / "schemas/figures-v1.json"))

    def test_separate_consumers_of_common_qualified_values(self):
        original = read(HOME / "schemas/figures-v1.json")
        for spec in original["figures"]:
            if spec["number"] in (9, 10, 11):
                continue
            off, on = panels(spec)
            self.assertTrue(off["output"].endswith("-mtp-off"))
            self.assertTrue(on["output"].endswith("-mtp-on"))
            self.assertEqual([off["mode"], on["mode"]], [False, True])
            rows = [{"engine": k} for k in original["series_order"]]
            bundle = SimpleNamespace(m={"engines": {x["engine"]: {"mtp": x["engine"].endswith("-mtp")} for x in rows}})
            for view in (off, on):
                chosen = select_mode(bundle, rows, view)
                self.assertEqual(len(chosen), 2)
                for x in chosen:
                    self.assertEqual(x["engine"].endswith("-mtp"), view["mode"])
        self.assertEqual(len(panels(original["figures"][-1])), 1)
        self.assertEqual(len(panels(original["figures"][-2])), 1)

"""Offline provenance gates, independent of the target device."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from evidence import validate_link, validate_reference_link
from shapes import PAIR, SCALE, cases_for
from tools.validate import digest, write


def manifest(shape):
    cases = cases_for(shape)
    for c in cases:
        c["lanes"] = [dict(fixture_id=f"code-{shape.length}-lane{i + 1}",
                           tokens={"sha256":str(i)}, reference={"sha256": str(i + 10)})
                      for i in range(c["concurrency"])]
    return dict(cases=cases, experiment_id=shape.name, parent="m5-omnicoder-v2",
                synthetic=False, engines={a: dict(unsupported={}) for a in cases[0]["arms"]})


class Lineage(unittest.TestCase):
    def test_matched_lanes_and_scopes(self):
        for shape in (PAIR, SCALE):
            m = manifest(shape)
            validate_link(shape, m)
            for path, replacement in [
                (("synthetic",), True),
                (("parent",), "different-parent"),
                (("cases", 1, "lanes", 0, "tokens", "sha256"), "other"),
                (("cases", 1, "lanes", 0, "reference", "sha256"), "other"),
                (("engines", "lwie-mtp", "unsupported"), {"pair": "skipped"}),
            ]:
                bad = deepcopy(m)
                at = bad
                for part in path[:-1]:
                    at = at[part]
                at[path[-1]] = replacement
                with self.assertRaises((ValueError, AssertionError)):
                    validate_link(shape, bad)

    def test_reference_digest_and_settings_bind_to_the_measured_lanes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            m = manifest(PAIR)
            m.update(model={"gguf": {"sha256": "model"}}, configuration={}, generation={})
            lanes = m["cases"][-1]["lanes"]
            records = {}
            for lane in lanes:
                key = lane["fixture_id"]
                ref = f"inputs/{key}-ref.json"
                output = root / "source" / ref
                write(output, {"ids": [1], "bytes_hex": "61"})
                lane.update(source_sha256=key, reference={"path": ref, "sha256": digest(output)})
                records[key] = {"source_sha256": key, "tokens": lane["tokens"].copy()}
            plan = dict(engine=m["engines"]["llama"], model=m["model"]["gguf"],
                        configuration={}, generation={}, cases=list(records), inputs=records)
            validate_reference_link(root, plan, m)
            with self.assertRaisesRegex(ValueError, "reference settings"):
                validate_reference_link(root, dict(plan, generation={"seed": 1}), m)
            with self.assertRaisesRegex(ValueError, "reference lane order"):
                validate_reference_link(root, dict(plan, cases=list(reversed(records))), m)
            write(root / "source" / lanes[0]["reference"]["path"], {"ids": [2], "bytes_hex": "62"})
            with self.assertRaisesRegex(ValueError, "preflight evidence"):
                validate_reference_link(root, plan, m)


if __name__ == "__main__":
    unittest.main()

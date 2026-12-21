"""Exercise control and launch gates with small in-memory examples."""

import unittest
from unittest.mock import patch

from measure import exclusion, gate, schedule
from tools.matrix import standard


def host(**changes):
    return dict(
        dict(
            thermal="Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\nNote: No CPU power status has been recorded",
            pressure="1",
            power="Now drawing from 'AC Power'",
            monotonic_ns=20,
            drift=0,
        ),
        **changes,
    )


class Measurement(unittest.TestCase):
    def test_exclude_the_whole_process_on_host_change(self):
        self.assertIsNone(exclusion(host(), host(monotonic_ns=40)))
        for key, update in [
            ("thermal", dict(thermal="CPU_Speed_Limit = 50")),
            ("pressure", dict(pressure="2")),
            ("power", dict(power="Battery")),
            ("clock", dict(monotonic_ns=1)),
            ("clock", dict(drift=-100000001)),
        ]:
            with self.subTest(key=key):
                self.assertEqual(
                    exclusion(host(), host(**(dict(monotonic_ns=30) | update))), key
                )

    def test_pair_qualification_precedes_campaign_preparation(self):
        from pathlib import Path

        from measure import prepare

        with (
            patch("qualify_pairs.verify", side_effect=ValueError("paired gate")) as check,
            self.assertRaisesRegex(ValueError, "paired gate"),
        ):
            prepare(Path("fresh"))
        check.assert_called_once_with(Path("fresh/qualification"))

    def test_coverage_counts_both_visits_and_all_workloads(self):
        cases = standard()
        for c in cases:
            for n in range(c["concurrency"]):
                c["lanes"].append(
                    {
                        "fixture_id": f"{c['content_class']}-{c['input_tokens']}-lane{n + 1}"
                    }
                )
        self.assertEqual(len(schedule(cases)), 65)
        with self.assertRaises(ValueError):
            schedule(cases[:-1])

    def test_failed_controls_stop_measurement_even_on_restart(self):
        event = dict(phase="measure", case_id="sweep")
        row = dict(phase="warmup", case_id="sweep", excluded=True, status="completed")
        with self.assertRaisesRegex(ValueError, "control"):
            gate(None, event, [row])
        with self.assertRaisesRegex(ValueError, "control"):
            gate(None, event, [dict(row, status="mismatch", excluded=False)])
        with (
            patch("measure.controls", return_value="A/A noise exceeds budget"),
            self.assertRaisesRegex(ValueError, "noise"),
        ):
            from types import SimpleNamespace

            b = SimpleNamespace(cases={"sweep": {}}, p={"visits": ["first", "reset"]})
            gate(b, dict(event, phase="warmup", order=1, iteration=1), [])


if __name__ == "__main__":
    unittest.main()

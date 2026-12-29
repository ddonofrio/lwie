import unittest

from tools.metrics import compare, derive, integrate, mtp_totals

NS = 10**9


def lane(i=0, shift=0):
    return dict(
        request_id=str(i),
        arrival_ns=0,
        prefill_start_ns=NS + shift,
        prefill_end_ns=3 * NS + shift,
        first_token_ns=4 * NS + shift,
        token_times_ns=[4 * NS + shift, 5 * NS + shift, 6 * NS + shift],
        last_token_ns=6 * NS + shift,
        delivery_end_ns=7 * NS + shift,
        actual_input=100,
        actual_output=3,
        context_capacity=512,
        occupied_at_first=100,
        cache_hits=0,
        clock_id="mono",
    )


def sample():
    return dict(
        batch_start_ns=0,
        batch_end_ns=8 * NS,
        requested_concurrency=2,
        actual_concurrency=2,
        requests=[lane(), lane(1, NS)],
        clock_id="mono",
        reset_ns=NS,
        visit="reset",
        memory=dict(generation_peak_bytes=2**31, peak_bytes=4 * 2**30),
        energy={},
        mtp_enabled=False,
    )


class Measurements(unittest.TestCase):
    def test_overlapping_intervals_share_one_clock_and_charge_reset(self):
        r = sample()
        m = derive(r)
        self.assertAlmostEqual(m["prefill_tps"], 200 / 3)
        self.assertAlmostEqual(m["generation_tps"], 4 / 3)
        self.assertAlmostEqual(m["through_first_tps"], 200 / 5)
        self.assertAlmostEqual(m["per_token_ns"], 3 * NS / 4)
        self.assertEqual(m["requests_hour"], 900)
        self.assertEqual(m["first_interval_ns"], NS)
        self.assertAlmostEqual(m["tokens_per_gib"], 2 / 3)
        self.assertIsNone(m["tokens_per_joule"])

    def test_clock_mismatch_and_nonoverlap(self):
        r = sample()
        r["requests"][1]["clock_id"] = "other"
        with self.assertRaises(ValueError):
            derive(r)
        r = sample()
        r["requests"][1]["token_times_ns"][1] = 0
        with self.assertRaises(ValueError):
            derive(r)
        r = sample()
        r["requests"][1] = lane(1, 7 * NS)
        r["batch_end_ns"] = 14 * NS
        with self.assertRaises(ValueError):
            derive(r)

    def test_partial_batch_and_short_output(self):
        r = sample()
        r.update(requests=[lane()], actual_concurrency=1)
        self.assertIsNone(derive(r)["generation_tps"])
        r.update(requested_concurrency=1)
        r["requests"][0].update(
            actual_output=1, token_times_ns=[4 * NS], last_token_ns=4 * NS
        )
        self.assertIsNone(derive(r)["generation_tps"])
        self.assertEqual(derive(r)["prefill_tps"], 50)
        r["requests"][0].update(prefill_start_ns=None, prefill_end_ns=None)
        self.assertIsNone(derive(r)["prefill_tps"])

    def test_energy_interpolation_and_units(self):
        trace = [[0, 0], [2 * NS, 2000], [4 * NS, 0]]
        self.assertEqual(integrate(trace, NS, 3 * NS), 3_000_000)
        with self.assertRaises(ValueError):
            integrate(trace, NS, 5 * NS)
        r = sample()
        r["energy"]["generation"] = dict(
            start_ns=4 * NS,
            end_ns=7 * NS,
            energy_uj=2_000_000,
            measurement_scope="system",
            method="integrated",
            basis="gross",
        )
        self.assertEqual(derive(r)["tokens_per_joule"], 2)
        for k, v in [
            ("measurement_scope", "gpu"),
            ("basis", "net"),
            ("energy_uj", 0),
            ("end_ns", 8 * NS),
        ]:
            previous = r["energy"]["generation"].copy()
            r["energy"]["generation"][k] = v
            self.assertIsNone(derive(r)["tokens_per_joule"])
            r["energy"]["generation"] = previous

    def test_energy_of_a_constant_power(self):
        self.assertEqual(integrate([[0, 2000], [NS, 2000]], 0, NS), 2_000_000)

    def test_an_invalid_power_trace_is_refused(self):
        flat = [[0, 2000], [NS, 2000], [2 * NS, 2000]]
        self.assertEqual(integrate(flat, 0, 2 * NS), 4_000_000)
        repeated = [flat[0], flat[1], flat[1], flat[2]]
        negative = [flat[0], [NS, -1], flat[2]]
        for name, trace, end, reason in [
            ("no width", flat, 0, "Trace coverage"),
            ("a repeated time", repeated, 2 * NS, "Power sample order"),
            ("a negative power", negative, 2 * NS, "Power sample order"),
        ]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                integrate(trace, 0, end)

    def test_truncated_draft_does_not_count_bonus_or_fallback(self):
        steps = [
            dict(
                proposed=4,
                accepted=3,
                rejected=1,
                depth=4,
                bonus=0,
                fallback=1,
                draft_ns=12,
                verify_ns=19,
            ),
            dict(
                proposed=2,
                accepted=2,
                rejected=0,
                depth=2,
                bonus=0,
                fallback=0,
                draft_ns=8,
                verify_ns=9,
            ),
        ]
        m = mtp_totals(steps, 4)
        self.assertEqual(m["accepted_per_verification"], 2.5)
        self.assertAlmostEqual(m["acceptance_fraction"], 5 / 6)
        self.assertIsNone(mtp_totals([], 4)["acceptance_fraction"])
        steps[0]["accepted"] = 4
        with self.assertRaises(ValueError):
            mtp_totals(steps, 4)
        self.assertIsNone(derive(sample())["accepted_per_verification"])

    def test_speedup_conventions(self):
        self.assertEqual(
            compare(30, 20),
            dict(speedup=1.5, speed_gain_pct=50, time_reduction_pct=100 / 3),
        )
        self.assertEqual(compare(20, 30, rate=True)["speedup"], 1.5)
        self.assertIsNone(compare(1, 0)["speedup"])

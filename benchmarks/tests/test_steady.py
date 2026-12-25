import unittest

from tools import steady

SECOND = 10**9
TEXT = """Machine model: Mac17,16
*** Sampled system activity (Fri Dec 25 21:44:30 2026 +0000) (503.21ms elapsed) ***

**** Processor usage ****
CPU Power: 2100 mW
GPU Power: 38012 mW
Combined Power (CPU + GPU + ANE): 40112 mW

**** GPU usage ****

GPU HW active frequency: 1618 MHz
GPU HW active residency:  99.80% (338 MHz:   0% 618 MHz: .10% 1578 MHz: 1.0% 1620 MHz:  98%)
GPU SW requested state: (P1 :   0% P2 : 100%)
GPU idle residency:   0.20%
GPU Power: 38012 mW

**** Thermal pressure ****

Current pressure level: Nominal
"""


def clocks(seconds, mhz=1620, busy=100, start=0):
    return [
        {"start_ns": round((start + k / 2) * SECOND), "end_ns": round((start + k / 2 + 0.5) * SECOND), "mhz": mhz, "busy": busy, "top_mhz": 1620.0, "gpu_mw": 38000}
        for k in range(2 * seconds)
    ]


def fans(seconds, rpm=4895, gpu_c=97, start=0):
    return [{"end_ns": round((start + k / 2) * SECOND), "gpu_c": gpu_c, "rpm": rpm, "rpm_max": 4900, "held": True, "system_w": 79} for k in range(2 * seconds + 1)]


class Samples(unittest.TestCase):
    def test_powermetrics_text_gives_the_clock_and_its_top(self):
        (sample,) = steady.power_samples(TEXT.splitlines(), lambda: 2 * SECOND)
        self.assertEqual((sample["mhz"], sample["top_mhz"], sample["busy"]), (1618, 1620, 99.8))
        self.assertEqual((sample["gpu_mw"], sample["cpu_mw"], sample["pressure"]), (38012, 2100, "Nominal"))
        self.assertEqual((sample["start_ns"], sample["end_ns"]), (2 * SECOND - 503_210_000, 2 * SECOND))

    def test_a_sample_without_every_field_is_kept_when_the_next_begins(self):
        head = "*** Sampled system activity (x) (500.00ms elapsed) ***"
        self.assertEqual(len(list(steady.power_samples([head, "GPU Power: 1 mW", head], lambda: SECOND))), 2)


class Judgement(unittest.TestCase):
    def test_a_run_at_the_top_clock_is_accepted(self):
        found = steady.judge(clocks(20) + fans(20), [(2 * SECOND, 18 * SECOND)])
        self.assertEqual((found["accepted"], found["reasons"]), (True, []))
        self.assertEqual((found["mhz"], found["slow_share"], found["gpu_c_max"]), (1620, 0, 97))

    def test_a_slow_clock_is_refused_only_inside_the_timed_interval(self):
        samples = clocks(10) + clocks(10, mhz=1441, start=10) + fans(20)
        self.assertIn("1588 MHz for 100%", steady.judge(samples, [(11 * SECOND, 19 * SECOND)])["reasons"][0])
        self.assertTrue(steady.judge(samples, [(SECOND, 9 * SECOND)])["accepted"])

    def test_a_slow_clock_with_pauses_is_not_the_heat(self):
        samples = clocks(9) + clocks(1, mhz=700, busy=60, start=9) + clocks(9, start=10) + fans(20)
        self.assertTrue(steady.judge(samples, [(0, 19 * SECOND)])["accepted"])

    def test_a_run_without_a_busy_sample_proves_no_clock(self):
        found = steady.judge(clocks(9, mhz=0, busy=3) + fans(9), [(0, 9 * SECOND)])
        self.assertEqual(found["reasons"], ["no sample has a busy GPU, so nothing shows its clock"])

    def test_an_interval_shorter_than_a_sample_takes_the_one_that_holds_it(self):
        found = steady.judge(clocks(9) + fans(9), [(SECOND * 11 // 10, SECOND * 12 // 10)])
        self.assertEqual((found["accepted"], found["mhz"]), (True, 1620))

    def test_the_fan_and_holes_in_the_record_refuse_a_run(self):
        self.assertIn("the fan fell to 3000 rpm", steady.judge(clocks(9) + fans(9, rpm=3000), [(0, 9 * SECOND)])["reasons"])
        self.assertIn("no clock sample for over 3 s", steady.judge(clocks(4) + fans(9), [(0, 9 * SECOND)])["reasons"])
        self.assertIn("no sensor sample for over 3 s", steady.judge(clocks(9) + fans(4), [(0, 9 * SECOND)])["reasons"])
        self.assertFalse(steady.judge([])["accepted"])


class Start(unittest.TestCase):
    STATE = {"energy_mode": "2", "power": "Now drawing from 'AC Power'", "engines": "", "disturbing": ""}

    def test_a_cool_mac_with_its_fan_up_can_start(self):
        self.assertEqual(steady.not_ready(fans(0, gpu_c=50)[0], self.STATE), ([], []))

    def test_heat_and_a_slow_fan_pass_with_time_and_settings_do_not(self):
        wait, never = steady.not_ready(fans(0, rpm=1000, gpu_c=90)[0], {**self.STATE, "energy_mode": "0", "engines": "77 lwied"})
        self.assertEqual((len(wait), len(never)), (2, 2))
        self.assertEqual(steady.not_ready(None, self.STATE)[0], ["no sensor sample yet"])


if __name__ == "__main__":
    unittest.main()

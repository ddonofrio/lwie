import tempfile
import unittest
from pathlib import Path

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
        self.assertIn("at 1441 of 1620 MHz", steady.judge(samples, [(11 * SECOND, 19 * SECOND)])["reasons"][0])
        self.assertTrue(steady.judge(samples, [(SECOND, 9 * SECOND)])["accepted"])

    def test_a_short_dip_that_costs_under_one_percent_is_accepted_and_shown(self):
        samples = clocks(6) + clocks(1, mhz=1550, start=6) + fans(7, gpu_c=63)
        found = steady.judge(samples, [(0, 7 * SECOND)])
        self.assertEqual((found["accepted"], found["mhz"], found["mhz_min"]), (True, 1610, 1550))
        self.assertGreater(found["slow_share"], 0.1)

    def test_an_interval_that_shows_no_temperature_is_refused(self):
        self.assertEqual(steady.judge(clocks(9, busy=50), [(0, SECOND)])["reasons"], ["no sensor sample at or after the timed interval"])

    def test_a_slow_clock_with_pauses_is_not_the_heat(self):
        samples = clocks(9) + clocks(1, mhz=700, busy=60, start=9) + clocks(9, start=10) + fans(20)
        self.assertTrue(steady.judge(samples, [(0, 19 * SECOND)])["accepted"])

    def test_the_clock_that_rises_after_a_pause_is_not_the_heat(self):
        def reply(mhz):
            pause, rise = clocks(1, mhz=600, busy=60), clocks(1, mhz=1450, start=1)[:1]
            return steady.judge(pause + rise + clocks(2, mhz=mhz, start=1.5) + fans(4), [(SECOND, 3 * SECOND)])

        self.assertEqual((reply(1620)["accepted"], reply(1620)["mhz_min"], reply(1620)["clock_share"], reply(1620)["rising_s"]), (True, 1620, 0.75, 0.5))
        self.assertIn("at 1441 of 1620 MHz", reply(1441)["reasons"][0])

    def test_single_busy_samples_between_pauses_show_no_clock_and_leave_the_heat_to_decide(self):
        samples = [row for k in range(9) for row in clocks(1, mhz=600, busy=60, start=k)[:1] + clocks(1, mhz=1441, start=k)[1:]]
        cool, hot = (steady.judge(samples + fans(9, gpu_c=c), [(0, 9 * SECOND)]) for c in (90, 101))
        self.assertEqual((cool["accepted"], cool["clock_share"], cool["rising_s"], hot["reasons"]), (True, 0, 4.5, ["the GPU reached 101 C"]))

    def test_a_run_with_pauses_is_judged_by_its_heat_and_says_that_no_clock_was_shown(self):
        reply = [(0, 9 * SECOND)]
        found = steady.judge(clocks(9, mhz=1400, busy=80) + fans(9), reply)
        self.assertEqual((found["accepted"], found["clock_share"], "mhz" in found), (True, 0, False))
        self.assertEqual(steady.judge(clocks(9, busy=80) + fans(9, gpu_c=101), reply)["reasons"], ["the GPU reached 101 C"])

    def test_the_verdict_says_how_much_of_the_interval_shows_the_clock(self):
        found = steady.judge(clocks(2) + clocks(6, busy=80, start=2) + fans(8), [(0, 8 * SECOND)])
        self.assertEqual((found["accepted"], found["clock_share"]), (True, 0.25))

    def test_an_interval_shorter_than_a_sample_takes_the_one_that_holds_it(self):
        found = steady.judge(clocks(9) + fans(9), [(SECOND * 11 // 10, SECOND * 12 // 10)])
        self.assertEqual((found["accepted"], found["mhz"], found["gpu_c_max"]), (True, 1620, 97))
        self.assertFalse(steady.judge(clocks(9) + fans(9, gpu_c=101), [(SECOND * 11 // 10, SECOND * 12 // 10)])["accepted"])

    def test_the_fan_and_holes_in_the_record_refuse_a_run(self):
        self.assertIn("the fan fell to 3000 rpm", steady.judge(clocks(9) + fans(9, rpm=3000), [(0, 9 * SECOND)])["reasons"])
        self.assertIn("no clock sample for over 3 s", steady.judge(clocks(4) + fans(9), [(0, 9 * SECOND)])["reasons"])
        self.assertIn("no sensor sample for over 3 s", steady.judge(clocks(9) + fans(4), [(0, 9 * SECOND)])["reasons"])
        self.assertFalse(steady.judge([])["accepted"])


class Failure(unittest.TestCase):
    def test_samples_that_could_not_be_read_refuse_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            run = steady.Run(Path(folder) / "a.samples.jsonl", ["ValueError()"])
            run.samples = clocks(9) + fans(9)
            self.assertEqual(run.verdict([(0, 9 * SECOND)])["reasons"], ["the samples could not be read: ValueError()"])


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

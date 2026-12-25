import ctypes
import unittest

import system_power as power


def reply(arm, visit, began, joules, text=(1, 2)):
    return "file", {"prompt": 0, "visit": visit, "arm": arm, "began": began, "ended": began + 2.0,
                    "joules": joules, "reply": list(text)}


class SystemPower(unittest.TestCase):
    def test_the_message_has_the_layout_of_the_controller(self):
        self.assertEqual(ctypes.sizeof(power.Message), 80)
        places = [getattr(power.Message, name).offset for name in ("info", "result", "command", "data", "bytes")]
        self.assertEqual(places, [28, 40, 42, 44, 48])

    def test_pairs_give_the_change_of_each_figure(self):
        # 10 W for the control and 11 W for the arm, late by half a second.
        samples = [(at / 20, 11.0 if 2.5 <= at / 20 < 4.5 else 10.0) for at in range(200)]
        replies = [reply("a", 0, 0.0, 5.0), reply("b", 0, 2.0, 6.0)]
        found = power.differences(samples, replies, "a", "b")
        self.assertAlmostEqual(found["process energy"][0], 20.0)
        self.assertAlmostEqual(found["machine energy"][0], 10.0)
        self.assertAlmostEqual(found["time"][0], 0.0)

    def test_unlike_texts_and_lone_arms_are_errors(self):
        samples = [(at / 20, 10.0) for at in range(200)]
        with self.assertRaises(ValueError):
            power.differences(samples, [reply("a", 0, 0.0, 5.0), reply("b", 0, 2.0, 6.0, (1, 3))], "a", "b")
        with self.assertRaises(ValueError):
            power.differences(samples, [reply("a", 0, 0.0, 5.0)], "a", "b")
        with self.assertRaises(ValueError):
            power.differences([], [reply("a", 0, 0.0, 5.0), reply("b", 0, 2.0, 6.0)], "a", "b")


if __name__ == "__main__":
    unittest.main()

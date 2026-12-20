import unittest

from tools.metrics import mtp_totals


def step(depth, accepted, *, fallback=0, bonus=0):
    return dict(
        depth=depth,
        proposed=depth,
        accepted=accepted,
        rejected=depth - accepted,
        fallback=fallback,
        bonus=bonus,
        draft_ns=7,
        verify_ns=11,
    )


class DraftTail(unittest.TestCase):
    def test_partial_match_leaves_room_for_a_final_correction(self):
        # Eight tokens remain after the anchor. The first step emits five.
        steps = [
            step(4, 4, bonus=1),
            step(3, 1, fallback=1),
            step(1, 0, fallback=1),
        ]
        totals = mtp_totals(steps, 4)
        self.assertEqual(totals["draft_tokens_proposed"], 8)
        self.assertEqual(totals["draft_tokens_accepted"], 5)
        self.assertEqual(totals["draft_tokens_rejected"], 3)
        self.assertEqual(totals["fallback_tokens"], 2)
        self.assertEqual(totals["bonus_tokens"], 1)
        self.assertEqual(totals["verification_steps"], 3)
        self.assertEqual(totals["acceptance_fraction"], 5 / 8)

    def test_consecutive_corrections_shorten_each_proposal_by_one(self):
        steps = [
            step(3, 0, fallback=1),
            step(2, 0, fallback=1),
            step(1, 1),
        ]
        totals = mtp_totals(steps, 4)
        self.assertEqual(totals["draft_tokens_proposed"], 6)
        self.assertEqual(totals["draft_tokens_accepted"], 1)
        self.assertEqual(totals["fallback_tokens"], 2)
        self.assertEqual(totals["bonus_tokens"], 0)

    def test_four_remaining_outputs_require_a_full_proposal(self):
        steps = [step(3, 1, fallback=1), step(2, 1, fallback=1)]
        with self.assertRaises(ValueError):
            mtp_totals(steps, 4)

    def test_final_bonus_requires_a_full_proposal(self):
        totals = mtp_totals([step(4, 4, bonus=1)], 4)
        self.assertEqual(totals["bonus_tokens"], 1)
        with self.assertRaises(ValueError):
            mtp_totals([step(3, 3, bonus=1)], 4)

    def test_budget_is_independent_of_early_stop(self):
        stop = [step(4, 1)]
        self.assertEqual(mtp_totals(stop, 4, budget=10)["verification_steps"], 1)
        with self.assertRaises(ValueError):
            mtp_totals([step(2, 2)], 4, budget=10)
        with self.assertRaises(ValueError):
            mtp_totals([step(4, 4, bonus=1)], 4, budget=4)

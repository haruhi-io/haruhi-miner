"""Share gate: 4 GB or less is not an option and earns no coins."""

from __future__ import annotations

import unittest

from miner.share import evaluate_share, share_reward_atoms


class ShareTests(unittest.TestCase):
    def test_four_gb_or_less_is_refused_and_earns_nothing(self) -> None:
        for total in (1, 2, 4):
            decision = evaluate_share(total)
            self.assertFalse(decision["accepted"])
            self.assertFalse(decision["option_available"])
            self.assertFalse(decision["earns_coins"])
            self.assertEqual(decision["share_gb"], 0)
        for total, asked in ((16, 4), (32, 2), (32, 1), (64, 4)):
            decision = evaluate_share(total, asked)
            self.assertFalse(decision["accepted"], (total, asked))
            self.assertFalse(decision["earns_coins"])
            self.assertEqual(decision["share_gb"], 0)

    def test_thirty_two_gb_can_lend_sixteen(self) -> None:
        decision = evaluate_share(32, 16)
        self.assertTrue(decision["accepted"])
        self.assertTrue(decision["earns_coins"])
        self.assertEqual(decision["share_gb"], 16)
        self.assertGreater(decision["chapters"], 0)

    def test_sixteen_gb_defaults_above_the_floor(self) -> None:
        decision = evaluate_share(16)
        self.assertTrue(decision["accepted"])
        self.assertGreater(decision["share_gb"], 4)

    def test_payout_gives_small_shares_zero(self) -> None:
        atoms = share_reward_atoms(100, [16, 4, 8, 1])
        self.assertEqual(atoms[1], 0)
        self.assertEqual(atoms[3], 0)
        self.assertEqual(sum(atoms), 100)
        self.assertGreater(atoms[0], atoms[2])

    def test_only_small_shares_pay_nothing(self) -> None:
        self.assertEqual(share_reward_atoms(50, [4, 2, 1]), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()

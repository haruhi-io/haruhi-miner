"""Tokenomics: decay + permanent tail (never zero)."""

from __future__ import annotations

import unittest

from chain.emission import TAIL_COINS, reward_atoms, reward_coins


class EmissionTests(unittest.TestCase):
    def test_never_zero(self) -> None:
        for h in (1, 100, 210_000, 1_000_000, 10_000_000):
            self.assertGreaterEqual(reward_coins(h), TAIL_COINS)

    def test_decays_then_floors(self) -> None:
        self.assertAlmostEqual(reward_coins(1), 50.0)
        mid = reward_coins(210_000)
        self.assertLess(mid, 50.0)
        self.assertGreater(mid, TAIL_COINS)
        late = reward_coins(5_000_000)
        self.assertEqual(late, TAIL_COINS)

    def test_atoms_positive(self) -> None:
        self.assertGreater(reward_atoms(1), 0)
        self.assertEqual(reward_atoms(5_000_000), int(round(TAIL_COINS * 100_000_000)))


if __name__ == "__main__":
    unittest.main()
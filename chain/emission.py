"""Decaying emission with permanent tail (see docs/tokenomics.md)."""

from __future__ import annotations

ATOMS_PER_COIN = 100_000_000
R0_COINS = 50.0
HALF_LIFE_BLOCKS = 210_000
TAIL_COINS = 0.5


def reward_coins(height: int) -> float:
    if height < 1:
        return 0.0
    decay = R0_COINS * (0.5 ** ((height - 1) / HALF_LIFE_BLOCKS))
    return max(decay, TAIL_COINS)


def reward_atoms(height: int) -> int:
    return int(round(reward_coins(height) * ATOMS_PER_COIN))


def cumulative_supply_coins(max_height: int) -> float:
    return sum(reward_coins(h) for h in range(1, max_height + 1))


def soft_cap_estimate(heights: int = 2_000_000) -> dict[str, float]:
    """Rough supply stats for docs / explorers."""
    total = cumulative_supply_coins(heights)
    tail_start = next(
        (h for h in range(1, heights + 1) if reward_coins(h) <= TAIL_COINS + 1e-12),
        heights,
    )
    return {
        "heights": float(heights),
        "total_coins": total,
        "tail_start_height": float(tail_start),
        "tail_coins_per_block": TAIL_COINS,
    }


if __name__ == "__main__":
    print("height 1:", reward_coins(1), "coins")
    print("height 210000:", reward_coins(210_000), "coins")
    print("height 1_000_000:", reward_coins(1_000_000), "coins")
    print(soft_cap_estimate())
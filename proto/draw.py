"""Weighted random ranking that every node (and wallet) computes the same way.

Used by the chain to draw validator committees (chain/committee.py) and by
wallets to pick a miner themselves (wallet/selfpay.py), so a gateway chooses
neither.

Each name gets its own key from the seed and its own weight only
(an "exponential race": key = -log2(u) / weight, u = sha256(seed|name) as a
fraction; smallest key first). The chance of ranking first is proportional
to weight, as in ordinary weighted sampling, but one name's place does not
depend on who else is in the pool. So leaving a name out (the job's miner, a
dispute's beneficiary) or a small change in someone else's weight does not
reshuffle everyone, and can't be used to re-roll a draw.

Integer arithmetic only: the log is fixed-point, and keys are compared as
exact fractions.
"""

from __future__ import annotations

import hashlib
from fractions import Fraction

_FRAC_BITS = 32


def _neg_log2(h: int) -> int:
    """-log2(h / 2**256) for 1 <= h < 2**256, in units of 2**-32 (floor)."""
    n = h.bit_length()
    y = (h << (256 - n)) >> (255 - 62)  # mantissa in [2**62, 2**63): h / 2**(n-1) in [1, 2)
    frac = 0
    for _ in range(_FRAC_BITS):
        y = (y * y) >> 62
        frac <<= 1
        if y >> 63:
            frac |= 1
            y >>= 1
    log2_h = ((n - 1) << _FRAC_BITS) + frac
    return (256 << _FRAC_BITS) - log2_h


def rank_key(seed: str, name: str, weight: int) -> Fraction:
    h = int.from_bytes(hashlib.sha256(f"{seed}|{name}".encode()).digest(), "big") or 1
    return Fraction(_neg_log2(h), int(weight))


def weighted_rank(pool: dict[str, int], seed: str, count: int) -> list[str]:
    """Up to `count` names from `pool` (name -> positive weight), heaviest
    luck first. P(first) is proportional to weight."""
    names = [a for a, w in pool.items() if int(w) > 0]
    names.sort(key=lambda a: (rank_key(seed, a, pool[a]), a))
    return names[: max(0, int(count))]

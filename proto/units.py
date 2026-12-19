"""Coin amounts as people read them."""

from __future__ import annotations

ATOMS_PER_COIN = 100_000_000


def hrh(atoms: int) -> str:
    """`44092086000` -> `440.92086 HRH`: exact, without trailing zeros."""
    sign = "-" if atoms < 0 else ""
    whole, frac = divmod(abs(int(atoms)), ATOMS_PER_COIN)
    text = f"{whole:,}"
    if frac:
        text += "." + f"{frac:08d}".rstrip("0")
    return f"{sign}{text} HRH"

"""RAM share eligibility.

A person sets the most memory they will lend. The app accepts that share only
when it is large enough to hold a model piece and still leave the computer
enough memory to keep running. A share of 4 GB or less is not an option and
earns no coins.
"""

from __future__ import annotations

OS_RESERVE_GB = 8.0
MIN_SHARE_GB = 4.0
CHAPTER_GB = 2.0

REFUSED_REASON = (
    "4 GB or less is not a share option. "
    "This computer cannot hold a model piece, so it earns no coins for sharing."
)


def room_gb(total_ram_gb: float) -> float:
    """Memory that can be lent after leaving the OS reserve."""
    return max(0.0, float(total_ram_gb) - OS_RESERVE_GB)


def default_share_gb(total_ram_gb: float) -> float:
    """Half the machine, capped by what is free after the OS reserve.

    A 32 GB computer defaults to 16 GB. Anything that cannot clear 4 GB is 0.
    """
    room = room_gb(total_ram_gb)
    if room <= MIN_SHARE_GB:
        return 0.0
    return min(room, float(total_ram_gb) / 2.0)


def evaluate_share(total_ram_gb: float, share_gb: float | None = None) -> dict:
    """Accept or refuse a share. Refusal pays nothing."""
    total = float(total_ram_gb)
    requested = default_share_gb(total) if share_gb is None else float(share_gb)
    room = room_gb(total)
    refused = {
        "accepted": False,
        "option_available": False,
        "total_ram_gb": total,
        "share_gb": 0.0,
        "chapters": 0,
        "earns_coins": False,
        "reason": REFUSED_REASON,
    }
    if total <= MIN_SHARE_GB or room <= MIN_SHARE_GB:
        return refused
    if requested <= MIN_SHARE_GB:
        return {
            "accepted": False,
            "option_available": True,
            "total_ram_gb": total,
            "share_gb": 0.0,
            "chapters": 0,
            "earns_coins": False,
            "reason": REFUSED_REASON,
        }
    if requested > room:
        return {
            "accepted": False,
            "option_available": True,
            "total_ram_gb": total,
            "share_gb": 0.0,
            "chapters": 0,
            "earns_coins": False,
            "reason": (
                f"A share of {requested:g} GB would leave less than "
                f"{OS_RESERVE_GB:g} GB for the computer. "
                f"The most this machine can lend is {room:g} GB."
            ),
        }
    return {
        "accepted": True,
        "option_available": True,
        "total_ram_gb": total,
        "share_gb": requested,
        "chapters": int(requested // CHAPTER_GB),
        "earns_coins": True,
        "reason": (
            "Share accepted. Coins are paid only when a request uses this piece, "
            "in proportion to its size."
        ),
    }


def share_reward_atoms(job_atoms: int, shares_gb: list[float]) -> list[int]:
    """Split a job's coins across pieces. A share of 4 GB or less gets 0."""
    if job_atoms <= 0:
        return [0 for _ in shares_gb]
    eligible = [gb if gb > MIN_SHARE_GB else 0.0 for gb in shares_gb]
    total = sum(eligible)
    if total <= 0:
        return [0 for _ in shares_gb]
    raw = [int(job_atoms * gb / total) for gb in eligible]
    # Give any leftover atom to the largest eligible piece so the split sums.
    leftover = job_atoms - sum(raw)
    if leftover and any(gb > 0 for gb in eligible):
        winner = max(range(len(eligible)), key=lambda i: eligible[i])
        raw[winner] += leftover
    return raw

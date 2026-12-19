"""Signed requests between validators and a gateway (gateway/validators.py).

Like proto/pull_auth.py for miners, but signed with the validator's wallet
key, whose address is its identity in the committee pool.
"""

from __future__ import annotations

import hashlib
import time

DOMAIN = b"haruhi-validator-v1|"


def signed_message(path: str, ts: str, body: bytes) -> bytes:
    return DOMAIN + path.encode() + b"|" + ts.encode() + b"|" + hashlib.sha256(body).digest()


def sign_headers(keypair, path: str, body: bytes, now: float | None = None) -> dict[str, str]:
    """Headers a validator sends (keypair: haruhi_wallet.keys.Keypair)."""
    from haruhi_wallet.keys import sign_message

    ts = str(int(now if now is not None else time.time()))
    return {
        "X-Validator-Key": keypair.public_key_hex,
        "X-Ts": ts,
        "X-Sig": sign_message(keypair, signed_message(path, ts, body)).hex(),
        "Content-Type": "application/json",
    }

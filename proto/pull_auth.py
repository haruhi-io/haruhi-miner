"""Signed requests between pull miners and the gateway (ROADMAP 1.7)."""

from __future__ import annotations

import hashlib
import time

DOMAIN = b"haruhi-pull-v1|"


def signed_message(path: str, ts: str, body: bytes) -> bytes:
    return DOMAIN + path.encode() + b"|" + ts.encode() + b"|" + hashlib.sha256(body).digest()


def sign_headers(identity, path: str, body: bytes, now: float | None = None) -> dict[str, str]:
    """Headers a miner sends (identity: shard.transport.NodeIdentity)."""
    ts = str(int(now if now is not None else time.time()))
    return {
        "X-Node-Id": identity.node_id,
        "X-Ts": ts,
        "X-Sig": identity.sign(signed_message(path, ts, body)).hex(),
        "Content-Type": "application/json",
    }


def miner_id_for(node_id: str) -> str:
    return f"m-{node_id[:16]}"

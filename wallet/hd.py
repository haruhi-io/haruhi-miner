"""Key derivation from the seed phrase: SLIP-0010, then Ed25519 + ML-DSA-65.

SLIP-0010 (the hardened-only form of BIP-32, with its "ed25519 seed" master
key) turns the seed and a path into 32 bytes. Every step is hardened, so the
whole tree is built from HMAC-SHA512 alone, which a quantum computer does not
break. Haruhi accounts use the BIP-44 layout m/44'/<coin_type>'/<account>'
(one key per account), with coin_type from wallet.network: 1031 on mainnet,
1 on testnet and regtest.

The account's key seed is sha256("haruhi-ml-dsa-65-v1|" + those 32 bytes).
It is the ML-DSA-65 seed, and wallet/keys.py makes the Ed25519 half from it
with one more hash. The tag keeps both apart from the Ed25519 key other
software would make from the same path.
"""

from __future__ import annotations

import hashlib
import hmac

from wallet.keys import Keypair, generate_keypair

HARDENED = 0x80000000
_CURVE_KEY = b"ed25519 seed"
_ML_DSA_65_DOMAIN = b"haruhi-ml-dsa-65-v1|"


def master_key(seed: bytes) -> tuple[bytes, bytes]:
    """(private key, chain code) for path m."""
    i = hmac.new(_CURVE_KEY, seed, hashlib.sha512).digest()
    return i[:32], i[32:]


def child_key(key: bytes, chain_code: bytes, index: int) -> tuple[bytes, bytes]:
    if index < HARDENED:
        raise ValueError("SLIP-0010 hardened derivation only")
    data = b"\x00" + key + index.to_bytes(4, "big")
    i = hmac.new(chain_code, data, hashlib.sha512).digest()
    return i[:32], i[32:]


def parse_path(path: str) -> list[int]:
    parts = path.strip().split("/")
    if parts[0] != "m":
        raise ValueError(f"path must start with m: {path!r}")
    out = []
    for p in parts[1:]:
        if not p.endswith(("'", "h", "H")):
            raise ValueError(f"every step must be hardened (add '): {path!r}")
        n = int(p[:-1])
        if not 0 <= n < HARDENED:
            raise ValueError(f"path index out of range: {p}")
        out.append(n + HARDENED)
    return out


def derive_private_key(seed: bytes, path: str) -> bytes:
    key, chain = master_key(seed)
    for index in parse_path(path):
        key, chain = child_key(key, chain, index)
    return key


def account_path(coin_type: int, account: int) -> str:
    return f"m/44'/{coin_type}'/{account}'"


def key_seed(seed: bytes, path: str) -> bytes:
    """The 32-byte key seed (the private key) of the account at `path`."""
    return hashlib.sha256(_ML_DSA_65_DOMAIN + derive_private_key(seed, path)).digest()


def derive_keypair(seed: bytes, path: str) -> Keypair:
    return generate_keypair(key_seed(seed, path))

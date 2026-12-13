"""Haruhi addresses: bech32m (prefix `haruhi` on mainnet, `testhrh` on testnet) of a public key hash.

An address is version 1 (`haruhi1p…`) and holds the full 32-byte SHA-256 of
a public key: the Ed25519 key followed by the ML-DSA-65 key (wallet/keys.py).
Both parts are post-quantum: the ML-DSA half of every signature resists
Shor's algorithm, and a 256-bit hash keeps 128 bits against Grover's search.
No other key type has an address: the version 0 addresses of the early
Ed25519-only testnet (`testhrh1q…`) are rejected everywhere.
"""

from __future__ import annotations

import hashlib

from wallet import network
from wallet.bech32 import decode_segwit_style, encode_segwit_style
from wallet.keys import PUBLIC_KEY_BYTES, Keypair, generate_keypair as _gen_kp

WITNESS_VERSION = 1
HASH_BYTES = 32
_NOT_A_WALLET_KEY_VERSION = 0


def hrp() -> str:
    """Address prefix for the current NETWORK (see wallet/network.py)."""
    return network.current().hrp


class AddressError(ValueError):
    pass


def pubkey_hash(public_key: bytes) -> bytes:
    """What an address commits to: the SHA-256 of a public key (both halves).

    Anything else (an Ed25519 or ML-DSA key alone, garbage) gets a 20-byte hash, which
    no valid address holds, so it can never claim an address."""
    digest = hashlib.sha256(public_key).digest()
    return digest if len(public_key) == PUBLIC_KEY_BYTES else digest[:20]


def pubkey_to_address(public_key_hex: str) -> str:
    """The address of a wallet key. A key of any other size gets a
    version 0 string that `is_valid_address` rejects, instead of an error,
    so callers comparing addresses need no special case."""
    prog = pubkey_hash(bytes.fromhex(public_key_hex))
    version = WITNESS_VERSION if len(prog) == HASH_BYTES else _NOT_A_WALLET_KEY_VERSION
    addr = encode_segwit_style(hrp(), version, prog)
    if addr is None:
        raise AddressError("failed to encode address")
    return addr


def _decode(address: str) -> bytes | None:
    # Lowercase only. Bech32m also allows an all-uppercase spelling of the same
    # address, but balances, nonces and HTLC records are keyed by the string, so a
    # second spelling would be a second account that no wallet shows.
    if not isinstance(address, str) or address != address.lower():
        return None
    decoded = decode_segwit_style(hrp(), address)
    if decoded is None or decoded[0] != WITNESS_VERSION or len(decoded[1]) != HASH_BYTES:
        return None
    return decoded[1]


def is_valid_address(address: str) -> bool:
    return _decode(address) is not None


def address_payload(address: str) -> bytes:
    payload = _decode(address)
    if payload is None:
        raise AddressError(f"invalid haruhi address: {address}")
    return payload


def generate_keypair() -> tuple[Keypair, str]:
    kp = _gen_kp()
    return kp, pubkey_to_address(kp.public_key_hex)

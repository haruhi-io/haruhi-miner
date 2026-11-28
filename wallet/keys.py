"""Ed25519 keypairs for PoUW."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass


@dataclass(frozen=True)
class Keypair:
    private_key_hex: str
    public_key_hex: str

    @property
    def private_key(self) -> bytes:
        return bytes.fromhex(self.private_key_hex)

    @property
    def public_key(self) -> bytes:
        return bytes.fromhex(self.public_key_hex)


def _ed25519_from_seed(seed: bytes) -> Keypair | None:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError:
        return None
    sk = Ed25519PrivateKey.from_private_bytes(seed)
    pk = sk.public_key()
    priv = sk.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub = pk.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return Keypair(private_key_hex=priv.hex(), public_key_hex=pub.hex())


def generate_keypair(seed: bytes | None = None) -> Keypair:
    raw = seed if seed is not None else secrets.token_bytes(32)
    if len(raw) != 32:
        raw = hashlib.sha256(raw).digest()
    kp = _ed25519_from_seed(raw)
    if kp is not None:
        return kp
    # Test-only fallback when `cryptography` is not installed.
    priv = raw
    pub = hashlib.sha256(b"pouw-fallback-pub:" + priv).digest()
    return Keypair(private_key_hex=priv.hex(), public_key_hex=pub.hex())


def sign_message(keypair: Keypair, message: bytes) -> bytes:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        return Ed25519PrivateKey.from_private_bytes(keypair.private_key).sign(message)
    except ImportError:
        return hashlib.sha256(keypair.private_key + b"|" + message).digest()


def verify_message(public_key_hex: str, message: bytes, signature: bytes) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex)).verify(
            signature, message
        )
        return True
    except ImportError:
        # Fallback keys cannot be verified without the private seed; reject.
        return False
    except Exception:  # noqa: BLE001
        return False
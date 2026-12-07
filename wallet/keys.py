"""Signing keys: Ed25519 and ML-DSA-65 together (a hybrid).

Every Haruhi key is this pair: wallet keys and node identity keys alike. A
signature is one Ed25519 signature followed by one ML-DSA-65 signature
(FIPS 204, the lattice scheme once called Dilithium3), and it is valid only
if both are. Forging one therefore takes breaking both schemes:

* a quantum computer breaks Ed25519 (Shor's algorithm) but not ML-DSA;
* a flaw in lattice cryptography, which is much younger, would break ML-DSA
  but not Ed25519.

One 32-byte seed makes both keys, side by side: the ML-DSA-65 seed is
sha256("haruhi-ml-dsa-65-v1|" + seed), the Ed25519 seed is
sha256("haruhi-ed25519-v1|" + seed). Neither comes from the other, so a leak
of one half's secret says nothing about the other half.

Both halves sign "haruhi-sig-v1|" + sha256(public key) + message, where the
public key is the whole pair. So neither half is a valid signature under any
other pair of keys, or as a plain Ed25519 or ML-DSA signature of the message.

Sizes: private key 32 bytes (the seed), public key 32 + 1,952 = 1,984 bytes,
signature 64 + 3,309 = 3,373 bytes. Needs `cryptography` 51 or newer.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass

KEY_ALGO = "ed25519+ml-dsa-65"
SEED_BYTES = 32
ED25519_PUBLIC_BYTES = 32
ED25519_SIGNATURE_BYTES = 64
ML_DSA_PUBLIC_BYTES = 1952
ML_DSA_SIGNATURE_BYTES = 3309
PUBLIC_KEY_BYTES = ED25519_PUBLIC_BYTES + ML_DSA_PUBLIC_BYTES
SIGNATURE_BYTES = ED25519_SIGNATURE_BYTES + ML_DSA_SIGNATURE_BYTES
PUBLIC_KEY_HEX = 2 * PUBLIC_KEY_BYTES
SIGNATURE_HEX = 2 * SIGNATURE_BYTES

_ML_DSA_65_SEED_DOMAIN = b"haruhi-ml-dsa-65-v1|"
_ED25519_SEED_DOMAIN = b"haruhi-ed25519-v1|"
_SIG_DOMAIN = b"haruhi-sig-v1|"


class PQUnavailable(RuntimeError):
    """This Python can't do ML-DSA. Raised instead of answering "bad
    signature", so a node that can't check a signature never passes for one
    that checked it and found it wrong."""


def _mldsa():
    try:
        from cryptography.hazmat.backends.openssl.backend import backend
        from cryptography.hazmat.primitives.asymmetric import mldsa

        if backend.mldsa_supported():
            return mldsa
    except (ImportError, AttributeError):
        pass
    raise PQUnavailable(
        "ML-DSA-65 (post-quantum signatures) needs cryptography>=51: pip install -U 'cryptography>=51'"
    )


def _ed25519():
    from cryptography.hazmat.primitives.asymmetric import ed25519

    return ed25519


def require_pq() -> None:
    """Raise PQUnavailable now if this process can't sign or verify ML-DSA."""
    _mldsa()


def is_public_key_hex(value: str) -> bool:
    """True if `value` has the size of a Haruhi public key (both halves) in hex."""
    return isinstance(value, str) and len(value) == PUBLIC_KEY_HEX


@dataclass(frozen=True)
class Keypair:
    private_key_hex: str  # the 32-byte seed
    public_key_hex: str  # Ed25519 key, then ML-DSA-65 key

    @property
    def private_key(self) -> bytes:
        return bytes.fromhex(self.private_key_hex)

    @property
    def public_key(self) -> bytes:
        return bytes.fromhex(self.public_key_hex)


def _private_keys(seed: bytes):
    """(Ed25519 private key, ML-DSA-65 private key) of a 32-byte seed."""
    if len(seed) != SEED_BYTES:
        raise ValueError("a key seed is 32 bytes")
    ml = _mldsa().MLDSA65PrivateKey.from_seed_bytes(hashlib.sha256(_ML_DSA_65_SEED_DOMAIN + seed).digest())
    ed = _ed25519().Ed25519PrivateKey.from_private_bytes(hashlib.sha256(_ED25519_SEED_DOMAIN + seed).digest())
    return ed, ml


def _public_bytes(ed, ml) -> bytes:
    return ed.public_key().public_bytes_raw() + ml.public_key().public_bytes_raw()


def _signed_bytes(public_key: bytes, message: bytes) -> bytes:
    """What both halves sign: the message, tied to the whole public key."""
    return _SIG_DOMAIN + hashlib.sha256(public_key).digest() + message


def public_key_from_seed(seed: bytes) -> bytes:
    return _public_bytes(*_private_keys(seed))


def generate_keypair(seed: bytes | None = None) -> Keypair:
    """A keypair from a 32-byte seed (random if none is given)."""
    raw = seed if seed is not None else secrets.token_bytes(SEED_BYTES)
    if len(raw) != SEED_BYTES:
        raw = hashlib.sha256(raw).digest()
    return Keypair(private_key_hex=raw.hex(), public_key_hex=public_key_from_seed(raw).hex())


def sign_with_seed(seed: bytes, message: bytes) -> bytes:
    """Ed25519 signature, then ML-DSA-65 signature. The ML-DSA half is hedged
    (the FIPS 204 default), so two signatures of one message differ."""
    ed, ml = _private_keys(seed)
    signed = _signed_bytes(_public_bytes(ed, ml), message)
    return ed.sign(signed) + ml.sign(signed)


def sign_message(keypair: Keypair, message: bytes) -> bytes:
    return sign_with_seed(keypair.private_key, message)


def verify_message(public_key_hex: str, message: bytes, signature: bytes) -> bool:
    """True only if both the Ed25519 half and the ML-DSA-65 half are valid."""
    mldsa = _mldsa()  # raises PQUnavailable: never report "bad signature" unchecked
    if not is_public_key_hex(public_key_hex) or len(signature) != SIGNATURE_BYTES:
        return False
    try:
        public_key = bytes.fromhex(public_key_hex)
        signed = _signed_bytes(public_key, message)
        ed_pub, ml_pub = public_key[:ED25519_PUBLIC_BYTES], public_key[ED25519_PUBLIC_BYTES:]
        ed_sig, ml_sig = signature[:ED25519_SIGNATURE_BYTES], signature[ED25519_SIGNATURE_BYTES:]
        _ed25519().Ed25519PublicKey.from_public_bytes(ed_pub).verify(ed_sig, signed)
        mldsa.MLDSA65PublicKey.from_public_bytes(ml_pub).verify(ml_sig, signed)
        return True
    except Exception:  # noqa: BLE001
        return False

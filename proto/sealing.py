"""Sealed prompts: only the miner and the job's validators can read them. Post-quantum.

The wallet encrypts the prompt with a fresh key K (ChaCha20-Poly1305) and
seals K to the chosen miner's encryption key. The gateway relays ciphertext
only. After answering, the miner seals K to each validator the chain drew
for the job, so they can judge it. The job commitment covers sha256(prompt)
instead of the prompt, so everyone can still check they hold the right one.

Sealing is hybrid: an X25519 exchange and an ML-KEM-768 encapsulation, both
fed to the key derivation. A sealed prompt recorded today stays secret from
a future quantum computer as long as ML-KEM holds, and from today's
attackers as long as either one holds.

An encryption key is the X25519 public key followed by the ML-KEM-768 one
(1,216 bytes). It is derived from the party's signing seed and published
with a signature by its signing key (Ed25519 + ML-DSA-65), so a gateway can't swap in a key
of its own.

Limit: this stops a curious or breached gateway, not one that deliberately
routes jobs to a miner it runs itself. Whoever picks the miner can be the
miner; only the chain choosing miners would close that.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ENC_KEY_DOMAIN = b"haruhi-enckey-v2|"
_NONCE = b"\x00" * 12  # every key below is used for exactly one message

X25519_BYTES = 32
KEM_PUBLIC_BYTES = 1184  # ML-KEM-768 encapsulation key
KEM_CIPHERTEXT_BYTES = 1088
ENC_PUBLIC_BYTES = X25519_BYTES + KEM_PUBLIC_BYTES
_HEADER_BYTES = X25519_BYTES + KEM_CIPHERTEXT_BYTES


def _mlkem():
    from cryptography.hazmat.backends.openssl.backend import backend
    from cryptography.hazmat.primitives.asymmetric import mlkem

    if not backend.mlkem_supported():
        raise RuntimeError("ML-KEM-768 (post-quantum encryption) needs cryptography>=51")
    return mlkem


def _raw(pub: X25519PublicKey) -> bytes:
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


@dataclass(frozen=True)
class EncPrivate:
    """A party's decryption key: its X25519 and ML-KEM-768 halves."""

    x25519: X25519PrivateKey
    mlkem: object  # MLKEM768PrivateKey

    @property
    def public_bytes(self) -> bytes:
        return _raw(self.x25519.public_key()) + self.mlkem.public_key().public_bytes_raw()


def enc_private_from_seed(seed: bytes) -> EncPrivate:
    """Both halves come from the signing seed through separate hashes."""
    return EncPrivate(
        X25519PrivateKey.from_private_bytes(hashlib.sha256(b"haruhi-enc-v1|" + seed).digest()),
        _mlkem().MLKEM768PrivateKey.from_seed_bytes(hashlib.sha512(b"haruhi-enc-mlkem-v1|" + seed).digest()),
    )


def enc_private_for(key) -> EncPrivate:
    """The encryption key of a wallet Keypair or a node identity."""
    if hasattr(key, "private_key_hex"):
        return enc_private_from_seed(bytes.fromhex(key.private_key_hex))
    return enc_private_from_seed(key.seed)


def enc_public_hex(priv: EncPrivate) -> str:
    return priv.public_bytes.hex()


def enc_key_message(enc_pubkey_hex: str) -> bytes:
    return ENC_KEY_DOMAIN + enc_pubkey_hex.encode()


def publish_enc_key(key) -> tuple[str, str]:
    """(enc public key hex, signature hex by the signing key) to advertise."""
    from proto.signing import sign_with

    pub = enc_public_hex(enc_private_for(key))
    _, sig = sign_with(key, enc_key_message(pub))
    return pub, sig


def enc_key_ok(signer_pubkey_hex: str, enc_pubkey_hex: str, sig_hex: str) -> bool:
    from proto.signing import verify

    return (isinstance(enc_pubkey_hex, str) and len(enc_pubkey_hex) == 2 * ENC_PUBLIC_BYTES
            and verify(signer_pubkey_hex, enc_key_message(enc_pubkey_hex), sig_hex))


def _kdf(shared: bytes, header: bytes, recipient: bytes) -> bytes:
    """`shared` = X25519 secret | ML-KEM secret; the header and the
    recipient's whole key are bound in, so neither half can be swapped."""
    return HKDF(algorithm=SHA256(), length=32, salt=None,
                info=b"haruhi-seal-v2|" + header + recipient).derive(shared)


def seal(recipient_enc_pubkey_hex: str, plaintext: bytes) -> str:
    """Encrypt to one encryption key. Hex of ephemeral X25519 key + ML-KEM ciphertext + ciphertext."""
    recipient = bytes.fromhex(recipient_enc_pubkey_hex)
    if len(recipient) != ENC_PUBLIC_BYTES:
        raise ValueError("not an encryption key (X25519 + ML-KEM-768)")
    eph = X25519PrivateKey.generate()
    kem_secret, kem_ct = _mlkem().MLKEM768PublicKey.from_public_bytes(recipient[X25519_BYTES:]).encapsulate()
    header = _raw(eph.public_key()) + kem_ct
    shared = eph.exchange(X25519PublicKey.from_public_bytes(recipient[:X25519_BYTES])) + kem_secret
    return (header + ChaCha20Poly1305(_kdf(shared, header, recipient)).encrypt(_NONCE, plaintext, None)).hex()


def open_sealed(priv: EncPrivate, sealed_hex: str) -> bytes:
    raw = bytes.fromhex(sealed_hex)
    if len(raw) < _HEADER_BYTES + 16:
        raise ValueError("sealed message too short")
    header, ct = raw[:_HEADER_BYTES], raw[_HEADER_BYTES:]
    shared = (priv.x25519.exchange(X25519PublicKey.from_public_bytes(header[:X25519_BYTES]))
              + priv.mlkem.decapsulate(header[X25519_BYTES:]))
    return ChaCha20Poly1305(_kdf(shared, header, priv.public_bytes)).decrypt(_NONCE, ct, None)


def encrypt_prompt(prompt: str) -> tuple[str, bytes]:
    """(ciphertext hex, the fresh key K)."""
    k = os.urandom(32)
    return ChaCha20Poly1305(k).encrypt(_NONCE, prompt.encode("utf-8"), None).hex(), k


def decrypt_prompt(ciphertext_hex: str, k: bytes) -> str:
    return ChaCha20Poly1305(k).decrypt(_NONCE, bytes.fromhex(ciphertext_hex), None).decode("utf-8")


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

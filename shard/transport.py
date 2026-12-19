"""Encrypted, authenticated links between nodes. Post-quantum.

Every node has a long-term identity key, Ed25519 and ML-DSA-65 together
(haruhi_wallet/keys.py). Its node_id is the public key in hex, so "who am I talking to" is the same question as "whose key signed
this". Two nodes open a session with a two-message handshake:

    initiator -> responder   hello:  I_static, I_x, I_kem, sig_I(ctx | I_x | I_kem)
    responder -> initiator   reply:  R_static, R_x, ct,    sig_R(ctx | I_x | I_kem | R_x | ct | I_static)

* The session secret is hybrid: an ephemeral X25519 exchange (I_x, R_x) and
  an ML-KEM-768 encapsulation (ct, to the initiator's one-time key I_kem),
  both fed to the key derivation. Traffic recorded today stays secret from a
  future quantum computer as long as ML-KEM holds, and from today's
  attackers as long as either one holds.
* Both are ephemeral, which gives forward secrecy: stealing a node's identity
  key later does not decrypt traffic recorded today.
* The responder's signature covers the initiator's ephemeral and static keys,
  so a reply cannot be replayed into another session or relayed by a
  man-in-the-middle claiming the initiator's ephemerals as its own.
* The initiator dials a known node_id (from the NodeAd) and refuses any
  other responder key.
* Session keys come from HKDF over both secrets, salted with a hash of the
  whole transcript, one key per direction.

Frames are AES-256-GCM with an 8-byte counter as the nonce (each key is
used in one direction of one session only, so nonces never repeat). A receiver
accepts only counters greater than the last one it accepted, so replays and
reflected frames fail. Optional associated data (e.g. a job_id) is
authenticated but not encrypted. AES-256 keeps 128 bits against a quantum
search.

What this protects: activations, layer seeding and receipts on the wire,
against anyone between the two nodes. What it does not: the node at the
other end decrypts what it receives, because it has to compute on it.
See docs/sharding.md "Prompt privacy".

Cost: a 10 KB activation ~0.01 ms to seal and open, bulk ~1.2 GB/s. The
handshake is about 6.6 kB each way and takes about 1.4 ms, once per session.
On a 40 Gbps USB4/DAC cable bulk crypto is slower than the wire, so
`should_encrypt` lets an owner skip it inside a cable group they trust.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import struct
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from chain.p2p import NETWORK_MAGIC
from haruhi_wallet.keys import (
    KEY_ALGO,
    PUBLIC_KEY_BYTES,
    SEED_BYTES,
    SIGNATURE_BYTES,
    public_key_from_seed,
    sign_with_seed,
    verify_message,
)

PROTOCOL = b"haruhi-link-v2"
MAX_COUNTER = 2**64 - 1
_RAW = serialization.Encoding.Raw
_RAW_PUB = serialization.PublicFormat.Raw

X25519_BYTES = 32
KEM_PUBLIC_BYTES = 1184  # ML-KEM-768 encapsulation key
KEM_CIPHERTEXT_BYTES = 1088


class HandshakeError(Exception):
    pass


class FrameError(Exception):
    pass


def _ctx() -> bytes:
    """Domain separation: protocol name + network magic (testnet != mainnet)."""
    return PROTOCOL + b"|" + NETWORK_MAGIC


def _pub_bytes(key) -> bytes:
    return key.public_key().public_bytes(_RAW, _RAW_PUB)


def _mlkem():
    from cryptography.hazmat.backends.openssl.backend import backend
    from cryptography.hazmat.primitives.asymmetric import mlkem

    if not backend.mlkem_supported():
        raise HandshakeError("ML-KEM-768 needs cryptography>=51")
    return mlkem


# ----------------------------------------------------------------- identity


@dataclass
class NodeIdentity:
    """Long-term node key. node_id = its public key (Ed25519, then ML-DSA-65), hex (3,968 characters)."""

    seed: bytes
    public_bytes: bytes = field(default=b"", repr=False)

    def __post_init__(self) -> None:
        if len(self.seed) != SEED_BYTES:
            raise ValueError("a node key seed is 32 bytes")
        if not self.public_bytes:
            self.public_bytes = public_key_from_seed(self.seed)

    @classmethod
    def generate(cls) -> "NodeIdentity":
        return cls(secrets.token_bytes(SEED_BYTES))

    @classmethod
    def from_seed(cls, seed: bytes) -> "NodeIdentity":
        return cls(seed)

    @classmethod
    def load_or_create(cls, path: str | Path) -> "NodeIdentity":
        """Encrypted with the key passphrase when one is available
        (haruhi_wallet/keyfile.py), and always on mainnet.

        A file from an older key format keeps its seed, but the seed now
        makes a different key, so the node gets a new node_id; the file is
        rewritten to say so."""
        from haruhi_wallet import keyfile

        p = Path(path)
        if p.exists():
            raw = json.loads(p.read_text("utf-8"))
            sealed = keyfile.is_sealed(raw)
            sealer = keyfile.sealer_for(p, sealed_on_disk=sealed, prompt=False)
            saved = sealer.open(raw) if sealed else raw
            ident = cls.from_seed(bytes.fromhex(saved["seed"]))
            # Rewrite an old format, or seal a plaintext key now that a passphrase is set.
            if saved.get("node_id") != ident.node_id or (sealer and not sealed):
                ident._write(p, sealer)
            return ident
        ident = cls.generate()
        ident._write(p, keyfile.sealer_for(p, sealed_on_disk=False, prompt=False))
        return ident

    def _write(self, p: Path, sealer=None) -> None:
        from haruhi_wallet import keyfile

        keyfile.write_json(p, {"algo": KEY_ALGO, "node_id": self.node_id, "seed": self.seed.hex()}, sealer)

    @property
    def node_id(self) -> str:
        return self.public_bytes.hex()

    def sign(self, msg: bytes) -> bytes:
        return sign_with_seed(self.seed, msg)


def verify_sig(node_id: str, msg: bytes, sig: bytes) -> bool:
    try:
        return verify_message(node_id, msg, sig)
    except ValueError:
        return False


# ---------------------------------------------------------------- channel


@dataclass
class SecureChannel:
    """One direction-pair of keys. Not thread-safe; use one per connection."""

    peer_id: str
    session_id: str
    _send: AESGCM
    _recv: AESGCM
    _send_ctr: int = 0
    _recv_ctr: int = -1
    _closed: bool = field(default=False)

    @staticmethod
    def _nonce(ctr: int) -> bytes:
        return b"\x00\x00\x00\x00" + struct.pack(">Q", ctr)

    def seal(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        if self._send_ctr >= MAX_COUNTER:
            raise FrameError("counter exhausted: open a new session")
        ctr = self._send_ctr
        self._send_ctr += 1
        return struct.pack(">Q", ctr) + self._send.encrypt(self._nonce(ctr), plaintext, aad)

    def open(self, frame: bytes, aad: bytes = b"") -> bytes:
        if len(frame) < 8 + 16:
            raise FrameError("frame too short")
        (ctr,) = struct.unpack(">Q", frame[:8])
        if ctr <= self._recv_ctr:
            raise FrameError("replayed or out-of-order frame")
        try:
            pt = self._recv.decrypt(self._nonce(ctr), frame[8:], aad)
        except InvalidTag as exc:
            raise FrameError("frame failed authentication") from exc
        self._recv_ctr = ctr
        return pt


def _derive(shared: bytes, transcript: bytes, initiator: bool, peer_id: str) -> SecureChannel:
    """`shared` = X25519 secret | ML-KEM secret."""
    th = hashlib.sha256(transcript).digest()
    okm = HKDF(algorithm=hashes.SHA256(), length=64, salt=th, info=_ctx() + b"|keys").derive(shared)
    k_i2r, k_r2i = okm[:32], okm[32:]
    send, recv = (k_i2r, k_r2i) if initiator else (k_r2i, k_i2r)
    return SecureChannel(
        peer_id=peer_id,
        session_id=th.hex()[:32],
        _send=AESGCM(send),
        _recv=AESGCM(recv),
    )


# ---------------------------------------------------------------- handshake
#
# Wire format (bytes, fixed length so there is nothing to parse ambiguously):
#   hello = I_static(1984) | I_x(32) | I_kem(1184) | sig(3373)   = 6573 bytes
#   reply = R_static(1984) | R_x(32) | ct(1088)    | sig(3373)   = 6477 bytes

_HELLO_BODY = PUBLIC_KEY_BYTES + X25519_BYTES + KEM_PUBLIC_BYTES
_REPLY_BODY = PUBLIC_KEY_BYTES + X25519_BYTES + KEM_CIPHERTEXT_BYTES
HELLO_LEN = _HELLO_BODY + SIGNATURE_BYTES
REPLY_LEN = _REPLY_BODY + SIGNATURE_BYTES


def _split(msg: bytes, middle: int) -> tuple[bytes, bytes, bytes, bytes]:
    """(static key, X25519 key, KEM key or ciphertext of `middle` bytes, signature)."""
    a, b = PUBLIC_KEY_BYTES, PUBLIC_KEY_BYTES + X25519_BYTES
    return msg[:a], msg[a:b], msg[b:b + middle], msg[b + middle:]


class Initiator:
    """Dial side. Knows the node_id it expects to reach."""

    def __init__(self, me: NodeIdentity, expect_peer_id: str) -> None:
        self.me = me
        self.expect = expect_peer_id.lower()
        self._eph = X25519PrivateKey.generate()
        self._eph_pub = _pub_bytes(self._eph)
        self._kem = _mlkem().MLKEM768PrivateKey.generate()
        self._kem_pub = self._kem.public_key().public_bytes_raw()
        self._hello: bytes | None = None

    def hello(self) -> bytes:
        if self._hello is None:  # signing is hedged: sign once so the hello is one fixed message
            sig = self.me.sign(_ctx() + b"|hello|" + self._eph_pub + self._kem_pub)
            self._hello = self.me.public_bytes + self._eph_pub + self._kem_pub + sig
        return self._hello

    def finish(self, reply: bytes) -> SecureChannel:
        if len(reply) != REPLY_LEN:
            raise HandshakeError("bad reply length")
        r_static, r_eph, ct, sig = _split(reply, KEM_CIPHERTEXT_BYTES)
        if r_static.hex() != self.expect:
            raise HandshakeError("responder is not the node we dialed")
        signed = _ctx() + b"|reply|" + self._eph_pub + self._kem_pub + r_eph + ct + self.me.public_bytes
        if not verify_sig(r_static.hex(), signed, sig):
            raise HandshakeError("responder signature invalid")
        try:
            shared = self._eph.exchange(X25519PublicKey.from_public_bytes(r_eph)) + self._kem.decapsulate(ct)
        except Exception as exc:  # noqa: BLE001
            raise HandshakeError("responder sent a bad key exchange") from exc
        transcript = self.hello()[:_HELLO_BODY] + reply[:_REPLY_BODY]  # everything but the signatures
        return _derive(shared, transcript, initiator=True, peer_id=r_static.hex())


def respond(
    me: NodeIdentity, hello: bytes, allow: set[str] | None = None
) -> tuple[bytes, SecureChannel]:
    """Answer a hello. `allow` optionally restricts which node_ids may connect
    (e.g. only the stage before this one in a pipeline)."""
    if len(hello) != HELLO_LEN:
        raise HandshakeError("bad hello length")
    i_static, i_eph, i_kem, sig = _split(hello, KEM_PUBLIC_BYTES)
    peer_id = i_static.hex()
    if peer_id == me.node_id:
        raise HandshakeError("refusing to talk to myself")
    if allow is not None and peer_id not in allow:
        raise HandshakeError("initiator not allowed")
    if not verify_sig(peer_id, _ctx() + b"|hello|" + i_eph + i_kem, sig):
        raise HandshakeError("initiator signature invalid")
    eph = X25519PrivateKey.generate()
    eph_pub = _pub_bytes(eph)
    try:
        kem_secret, ct = _mlkem().MLKEM768PublicKey.from_public_bytes(i_kem).encapsulate()
        shared = eph.exchange(X25519PublicKey.from_public_bytes(i_eph)) + kem_secret
    except HandshakeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HandshakeError("initiator sent a bad key exchange") from exc
    rsig = me.sign(_ctx() + b"|reply|" + i_eph + i_kem + eph_pub + ct + i_static)
    reply = me.public_bytes + eph_pub + ct + rsig
    transcript = hello[:_HELLO_BODY] + reply[:_REPLY_BODY]
    return reply, _derive(shared, transcript, initiator=False, peer_id=peer_id)


def should_encrypt(local_group: str | None, peer_group: str | None, trusted_groups: set[str]) -> bool:
    """Encrypt every link except one inside a cable group this node's owner
    listed in its own local config (e.g. TRUSTED_LINK_GROUPS). A link_group
    claimed in someone's NodeAd is never enough on its own."""
    return not (local_group and local_group == peer_group and local_group in trusted_groups)

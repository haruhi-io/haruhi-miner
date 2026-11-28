"""Encrypted, authenticated links between nodes.

Every node has a long-term Ed25519 identity. Its node_id is the public key
in hex, so "who am I talking to" is the same question as "whose key signed
this". Two nodes open a session with a two-message handshake:

    initiator -> responder   hello:  I_static, I_eph, sig_I(ctx | I_eph)
    responder -> initiator   reply:  R_static, R_eph, sig_R(ctx | I_eph | R_eph | I_static)

* Ephemeral X25519 keys give forward secrecy: stealing a node's identity key
  later does not decrypt traffic recorded today.
* The responder's signature covers the initiator's ephemeral and static key,
  so a reply cannot be replayed into another session or relayed by a
  man-in-the-middle claiming the initiator's ephemeral as its own.
* The initiator dials a known node_id (from the NodeAd) and refuses any
  other responder key.
* Session keys come from HKDF over the X25519 secret, salted with a hash of
  the whole transcript, one key per direction.

Frames are AES-256-GCM with an 8-byte counter as the nonce (each key is
used in one direction of one session only, so nonces never repeat). A receiver
accepts only counters greater than the last one it accepted, so replays and
reflected frames fail. Optional associated data (e.g. a job_id) is
authenticated but not encrypted.

What this protects: activations, layer seeding and receipts on the wire,
against anyone between the two nodes. What it does not: the node at the
other end decrypts what it receives, because it has to compute on it.
See docs/sharding.md "Prompt privacy".

Cost (measured on the dev PC, one core, seal + open): a 10 KB activation
~0.01 ms, the handshake ~0.6 ms once per session, bulk ~1.2 GB/s. That is
noise next to an internet hop, but on a 40 Gbps USB4/DAC cable bulk crypto
is slower than the wire, so `should_encrypt` lets an owner skip it inside a
cable group they trust.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from chain.p2p import NETWORK_MAGIC

PROTOCOL = b"haruhi-link-v1"
MAX_COUNTER = 2**64 - 1
_RAW = serialization.Encoding.Raw
_RAW_PUB = serialization.PublicFormat.Raw
_RAW_PRIV = serialization.PrivateFormat.Raw
_NOENC = serialization.NoEncryption()


class HandshakeError(Exception):
    pass


class FrameError(Exception):
    pass


def _ctx() -> bytes:
    """Domain separation: protocol name + network magic (testnet != mainnet)."""
    return PROTOCOL + b"|" + NETWORK_MAGIC


def _pub_bytes(key) -> bytes:
    return key.public_key().public_bytes(_RAW, _RAW_PUB)


# ----------------------------------------------------------------- identity


@dataclass
class NodeIdentity:
    """Long-term node key. node_id = Ed25519 public key, hex."""

    private_key: Ed25519PrivateKey

    @classmethod
    def generate(cls) -> "NodeIdentity":
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> "NodeIdentity":
        return cls(Ed25519PrivateKey.from_private_bytes(seed))

    @classmethod
    def load_or_create(cls, path: str | Path) -> "NodeIdentity":
        """Stored unencrypted, like wallet keys today (see STATUS hard to-dos)."""
        p = Path(path)
        if p.exists():
            return cls.from_seed(bytes.fromhex(json.loads(p.read_text("utf-8"))["seed"]))
        ident = cls.generate()
        p.parent.mkdir(parents=True, exist_ok=True)
        seed = ident.private_key.private_bytes(_RAW, _RAW_PRIV, _NOENC)
        p.write_text(json.dumps({"node_id": ident.node_id, "seed": seed.hex()}), "utf-8")
        return ident

    @property
    def public_bytes(self) -> bytes:
        return _pub_bytes(self.private_key)

    @property
    def node_id(self) -> str:
        return self.public_bytes.hex()

    def sign(self, msg: bytes) -> bytes:
        return self.private_key.sign(msg)


def verify_sig(node_id: str, msg: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(node_id)).verify(sig, msg)
        return True
    except (InvalidSignature, ValueError):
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
#   hello = I_static(32) | I_eph(32) | sig(64)                 = 128 bytes
#   reply = R_static(32) | R_eph(32) | sig(64)                 = 128 bytes

HELLO_LEN = REPLY_LEN = 128


class Initiator:
    """Dial side. Knows the node_id it expects to reach."""

    def __init__(self, me: NodeIdentity, expect_peer_id: str) -> None:
        self.me = me
        self.expect = expect_peer_id.lower()
        self._eph = X25519PrivateKey.generate()
        self._eph_pub = _pub_bytes(self._eph)

    def hello(self) -> bytes:
        sig = self.me.sign(_ctx() + b"|hello|" + self._eph_pub)
        return self.me.public_bytes + self._eph_pub + sig

    def finish(self, reply: bytes) -> SecureChannel:
        if len(reply) != REPLY_LEN:
            raise HandshakeError("bad reply length")
        r_static, r_eph, sig = reply[:32], reply[32:64], reply[64:]
        if r_static.hex() != self.expect:
            raise HandshakeError("responder is not the node we dialed")
        signed = _ctx() + b"|reply|" + self._eph_pub + r_eph + self.me.public_bytes
        if not verify_sig(r_static.hex(), signed, sig):
            raise HandshakeError("responder signature invalid")
        shared = self._eph.exchange(X25519PublicKey.from_public_bytes(r_eph))
        transcript = self.hello()[:64] + reply[:64]  # static/eph of both sides
        return _derive(shared, transcript, initiator=True, peer_id=r_static.hex())


def respond(
    me: NodeIdentity, hello: bytes, allow: set[str] | None = None
) -> tuple[bytes, SecureChannel]:
    """Answer a hello. `allow` optionally restricts which node_ids may connect
    (e.g. only the stage before this one in a pipeline)."""
    if len(hello) != HELLO_LEN:
        raise HandshakeError("bad hello length")
    i_static, i_eph, sig = hello[:32], hello[32:64], hello[64:]
    peer_id = i_static.hex()
    if peer_id == me.node_id:
        raise HandshakeError("refusing to talk to myself")
    if allow is not None and peer_id not in allow:
        raise HandshakeError("initiator not allowed")
    if not verify_sig(peer_id, _ctx() + b"|hello|" + i_eph, sig):
        raise HandshakeError("initiator signature invalid")
    eph = X25519PrivateKey.generate()
    eph_pub = _pub_bytes(eph)
    rsig = me.sign(_ctx() + b"|reply|" + i_eph + eph_pub + i_static)
    reply = me.public_bytes + eph_pub + rsig
    shared = eph.exchange(X25519PublicKey.from_public_bytes(i_eph))
    transcript = hello[:64] + reply[:64]
    return reply, _derive(shared, transcript, initiator=False, peer_id=peer_id)



def should_encrypt(local_group: str | None, peer_group: str | None, trusted_groups: set[str]) -> bool:
    """Encrypt every link except one inside a cable group this node's owner
    listed in its own local config (e.g. TRUSTED_LINK_GROUPS). A link_group
    claimed in someone's NodeAd is never enough on its own."""
    return not (local_group and local_group == peer_group and local_group in trusted_groups)

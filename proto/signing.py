"""What miners, validators and gateways sign, so nobody has to trust the gateway.

Every message is domain-separated JSON (sorted keys, no spaces) so a
signature for one purpose can never be replayed as another. All keys are
Ed25519 and ML-DSA-65 together (post-quantum, haruhi_wallet/keys.py):

* a **miner** signs its result with its node key (the one its pull requests
  are signed with; its miner id is `m-<first 16 hex>` of that key). The
  receipt binds the job, the answer's hash, the token count and the payout
  address, so a gateway can neither invent an answer nor redirect the pay.
* a **validator** signs its vote with its wallet key. Its identity is the
  address of that key, and the chain draws committees from addresses that did
  useful work recently (chain/committee.py).
* a **gateway** signs the release of a self-pay hold it placed.

The chain checks all of these from the signatures alone.
"""

from __future__ import annotations

import json
from typing import Any

from haruhi_wallet.keys import Keypair, sign_message, verify_message

RESULT_DOMAIN = "haruhi-result-v1"
VOTE_DOMAIN = "haruhi-vote-v1"
AUDIT_DOMAIN = "haruhi-audit-v1"
SPOT_DOMAIN = "haruhi-spot-v1"
RELEASE_DOMAIN = "haruhi-release-v1"


def _msg(domain: str, body: dict[str, Any]) -> bytes:
    return (domain + "|" + json.dumps(body, sort_keys=True, separators=(",", ":"))).encode()


def result_message(*, job_id: str, job_commitment: str, job_kind: str, model_id: str, output_hash: str,
                   tokens_generated: int, payout_address: str, trace_root: str = "",
                   trace_len: int = 0) -> bytes:
    """`trace_root` / `trace_len` commit the miner to its logit trace
    (proto/trace.py) before anyone picks a position to check. `job_kind` is
    the kind the job committed to."""
    return _msg(RESULT_DOMAIN, {
        "job_id": job_id, "job_commitment": job_commitment, "job_kind": job_kind, "model_id": model_id,
        "output_hash": output_hash, "tokens_generated": int(tokens_generated),
        "payout_address": payout_address, "trace_root": trace_root, "trace_len": int(trace_len),
    })


def spot_message(*, job_id: str, job_commitment: str, output_hash: str, trace_root: str,
                 positions: list[int], match: bool, beneficiary: str, miner_pubkey: str) -> bytes:
    """A checker's verdict on the checked positions of a job's trace
    (`match`: every one of them is the model's). It names the
    miner key whose signed receipt and signed reveal the checker saw, so the
    verdict can't be turned on another miner."""
    return _msg(SPOT_DOMAIN, {
        "job_id": job_id, "job_commitment": job_commitment, "output_hash": output_hash,
        "trace_root": trace_root, "positions": [int(p) for p in positions], "match": bool(match),
        "beneficiary": beneficiary, "miner_pubkey": miner_pubkey,
    })


def miner_auth_message(miner_pubkey: str, payout_address: str) -> bytes:
    """Signed by a payout address's key: "this node key mines for me". Work
    is credited to, and penalties fall on, the payout address, so nobody may
    name an address that hasn't agreed to it."""
    return _msg("haruhi-miner-auth-v1", {"miner_pubkey": miner_pubkey, "payout_address": payout_address})


def miner_auth_ok(miner_pubkey: str, payout_address: str, payout_pubkey: str, payout_sig: str) -> bool:
    try:
        return (validator_address(payout_pubkey) == payout_address
                and verify(payout_pubkey, miner_auth_message(miner_pubkey, payout_address), payout_sig))
    except (TypeError, ValueError):
        return False


def sealer_auth_message(sealer_pubkey: str, address: str) -> bytes:
    """Signed by a pool address's key: "this sealer key seals for me"
    (docs/pouw.md "Who seals"). The sealing node then holds a key with no
    coins on it, not the address's own."""
    return _msg("haruhi-sealer-auth-v1", {"sealer_pubkey": sealer_pubkey, "address": address})


def sealer_auth_ok(sealer_pubkey: str, address: str, auth_pubkey: str, auth_sig: str) -> bool:
    try:
        return (validator_address(auth_pubkey) == address
                and verify(auth_pubkey, sealer_auth_message(sealer_pubkey, address), auth_sig))
    except (TypeError, ValueError):
        return False


def seal_message(block_hash: str) -> bytes:
    """What a sealer signs: the block hash, which covers every field but the signature."""
    return _msg("haruhi-seal-v1", {"hash": block_hash})


def reveal_message(*, job_id: str, trace_root: str, positions: list[int], reveal_hash: str) -> bytes:
    """The miner's signature on what it revealed for a spot check: nobody can
    hand checkers a made-up reveal in its name."""
    return _msg("haruhi-reveal-v1", {"job_id": job_id, "trace_root": trace_root,
                                     "positions": [int(p) for p in positions], "reveal_hash": reveal_hash})


def reveal_hash(reveal: dict[str, Any]) -> str:
    import hashlib

    body = {k: reveal.get(k) for k in ("positions", "tokens", "leaves", "leaves_root")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reveal_signed_ok(reveal: Any, job_id: str, trace_root: str, positions: list[int],
                     miner_pubkey: str) -> bool:
    try:
        msg = reveal_message(job_id=job_id, trace_root=trace_root, positions=positions,
                             reveal_hash=reveal_hash(reveal))
        return verify(miner_pubkey, msg, str(reveal.get("signature", "")))
    except (TypeError, ValueError, AttributeError):
        return False


def vote_message(*, job_id: str, job_commitment: str, output_hash: str, accept: bool,
                 seed_height: int) -> bytes:
    """`seed_height` is the block the job's committee was drawn from. Signing
    it means a vote can't be reused to pass the job under another draw."""
    return _msg(VOTE_DOMAIN, {
        "job_id": job_id, "job_commitment": job_commitment, "output_hash": output_hash,
        "accept": bool(accept), "seed_height": int(seed_height),
    })


def audit_message(*, job_id: str, job_commitment: str, output_hash: str, accept: bool,
                  beneficiary: str) -> bytes:
    """An auditor's verdict on a disputed job. It names who gets the
    disputer's share of any slash, so nobody relaying it can take that."""
    return _msg(AUDIT_DOMAIN, {
        "job_id": job_id, "job_commitment": job_commitment, "output_hash": output_hash,
        "accept": bool(accept), "beneficiary": beneficiary,
    })


def bind_seed(inner_commitment: str, seed_height: int) -> str:
    """A job's commitment once it names the block its validators are drawn
    from. The chain recomputes this from the two parts, so the seed a payment
    signed for is the seed the work is judged under."""
    import hashlib

    return hashlib.sha256(f"haruhi-job-v2|{inner_commitment}|{int(seed_height)}".encode()).hexdigest()


def release_message(txid: str) -> bytes:
    return _msg(RELEASE_DOMAIN, {"txid": txid})


def sign_with(key: Any, message: bytes) -> tuple[str, str]:
    """(public key hex, signature hex) for a wallet Keypair or a node identity."""
    if isinstance(key, Keypair):
        return key.public_key_hex, sign_message(key, message).hex()
    return key.node_id, key.sign(message).hex()


def verify(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    if not public_key_hex or not signature_hex:
        return False
    try:
        return verify_message(public_key_hex, message, bytes.fromhex(signature_hex))
    except ValueError:
        return False


def miner_id_of(public_key_hex: str) -> str:
    """Same naming as pull miners (proto.pull_auth.miner_id_for)."""
    return f"m-{public_key_hex[:16]}"


def validator_address(public_key_hex: str) -> str:
    from haruhi_wallet.address import pubkey_to_address

    return pubkey_to_address(public_key_hex)

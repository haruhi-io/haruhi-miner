"""Signed account-model transfers for PoUW."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

from pydantic import BaseModel, Field

from wallet.address import AddressError, address_payload, is_valid_address, pubkey_hash
from wallet.keys import Keypair, sign_message, verify_message


class TransferTx(BaseModel):
    txid: str = ""
    from_address: str
    to_address: str
    atoms: int
    fee_atoms: int = 0
    nonce: int
    public_key_hex: str
    signature_hex: str = ""
    created_at: float = Field(default_factory=time.time)
    # Set when the user pays a miner for one job directly (self-pay). The chain
    # then accepts this transfer only as the payment of the job with this
    # commitment, in the same block, never on its own. Signed only when set,
    # so transfers made before this field existed keep their txids.
    job_commitment: str = ""
    # Free text the receiver reads, e.g. an exchange's deposit tag (GO-LIVE 3.12).
    # Up to MAX_MEMO_CHARS printable ASCII characters; signed only when set, like
    # job_commitment, so transfers without one keep their txids.
    memo: str = ""

    def signing_payload(self) -> bytes:
        body = {
            "from_address": self.from_address,
            "to_address": self.to_address,
            "atoms": self.atoms,
            "fee_atoms": self.fee_atoms,
            "nonce": self.nonce,
            "public_key_hex": self.public_key_hex,
            "created_at": self.created_at,
        }
        if self.job_commitment:
            body["job_commitment"] = self.job_commitment
        if self.memo:
            body["memo"] = self.memo
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()

    def compute_txid(self) -> str:
        return hashlib.sha256(self.signing_payload() + bytes.fromhex(self.signature_hex or "00")).hexdigest()


@dataclass
class TxValidationResult:
    ok: bool
    error: str = ""


def build_signed_transfer(
    *,
    keypair: Keypair,
    from_address: str,
    to_address: str,
    atoms: int,
    nonce: int,
    fee_atoms: int = 0,
    job_commitment: str = "",
    memo: str = "",
) -> TransferTx:
    if atoms <= 0:
        raise ValueError("atoms must be positive")
    if fee_atoms < 0:
        raise ValueError("fee_atoms must be >= 0")
    if not is_valid_address(from_address) or not is_valid_address(to_address):
        raise AddressError("invalid pouw address")
    if pubkey_hash(keypair.public_key) != address_payload(from_address):
        raise AddressError("keypair does not match from_address")

    tx = TransferTx(
        from_address=from_address,
        to_address=to_address,
        atoms=atoms,
        fee_atoms=fee_atoms,
        nonce=nonce,
        public_key_hex=keypair.public_key_hex,
        job_commitment=job_commitment,
        memo=memo,
    )
    check = _check_job_commitment(job_commitment) or _check_memo(memo)
    if check:
        raise ValueError(check)
    sig = sign_message(keypair, tx.signing_payload())
    tx.signature_hex = sig.hex()
    tx.txid = tx.compute_txid()
    return tx


def _check_job_commitment(value: str) -> str:
    """'' if `value` is empty or a sha256 hex digest, else the error."""
    if not value:
        return ""
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        return "job_commitment must be 64 lowercase hex characters"
    return ""


MAX_MEMO_CHARS = 64


def _check_memo(value: str) -> str:
    """'' if `value` is a valid memo (empty, or up to 64 printable ASCII characters), else the error."""
    if len(value) > MAX_MEMO_CHARS:
        return f"memo is at most {MAX_MEMO_CHARS} characters"
    if any(not (0x20 <= ord(c) <= 0x7E) for c in value):
        return "memo must be printable ASCII (no control or non-ASCII characters)"
    return ""


def verify_transfer(tx: TransferTx) -> TxValidationResult:
    if not is_valid_address(tx.from_address) or not is_valid_address(tx.to_address):
        return TxValidationResult(False, "invalid address")
    if tx.atoms <= 0:
        return TxValidationResult(False, "atoms must be positive")
    if tx.fee_atoms < 0:
        return TxValidationResult(False, "negative fee")
    if tx.from_address == tx.to_address:
        return TxValidationResult(False, "self-transfer forbidden")
    bad = _check_job_commitment(tx.job_commitment) or _check_memo(tx.memo)
    if bad:
        return TxValidationResult(False, bad)
    try:
        expected = address_payload(tx.from_address)
    except AddressError as exc:
        return TxValidationResult(False, str(exc))
    if pubkey_hash(bytes.fromhex(tx.public_key_hex)) != expected:
        return TxValidationResult(False, "public key does not match from_address")
    if not tx.signature_hex:
        return TxValidationResult(False, "missing signature")
    if not verify_message(tx.public_key_hex, tx.signing_payload(), bytes.fromhex(tx.signature_hex)):
        return TxValidationResult(False, "bad signature")
    if not tx.txid:
        return TxValidationResult(False, "missing txid")
    if tx.compute_txid() != tx.txid:
        return TxValidationResult(False, "txid mismatch")
    return TxValidationResult(True)
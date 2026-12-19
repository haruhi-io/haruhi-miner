"""Validator deposits: bond and unbond transactions.

A validator locks coins as a deposit (`bond`). While at least
VALIDATOR_BOND_ATOMS is locked, and it has recent work, the chain may draw
it to judge jobs (chain/committee.py). `unbond` starts a withdrawal: the
coins stop counting at once but only return after UNBOND_DELAY_BLOCKS, so a
validator can't vote dishonestly and leave before a dispute lands. A slash
takes part of everything still locked, including coins on their way out.

Same account model as transfers: one nonce sequence per address, fee burned.
"""

from __future__ import annotations

import hashlib
import json
import time

from pydantic import BaseModel, Field

from haruhi_wallet.address import AddressError, address_payload, is_valid_address, pubkey_hash
from haruhi_wallet.keys import Keypair, sign_message, verify_message
from haruhi_wallet.tx import TxValidationResult

KINDS = ("bond", "unbond")


class BondTx(BaseModel):
    kind: str  # "bond" | "unbond"
    txid: str = ""
    from_address: str
    atoms: int  # to lock (bond) or to start withdrawing (unbond)
    fee_atoms: int
    nonce: int
    public_key_hex: str
    signature_hex: str = ""
    created_at: float = Field(default_factory=time.time)

    def signing_payload(self) -> bytes:
        body = {
            "kind": self.kind,
            "from_address": self.from_address,
            "atoms": self.atoms,
            "fee_atoms": self.fee_atoms,
            "nonce": self.nonce,
            "public_key_hex": self.public_key_hex,
            "created_at": self.created_at,
        }
        return ("haruhi-bond-v1|" + json.dumps(body, sort_keys=True, separators=(",", ":"))).encode()

    def compute_txid(self) -> str:
        return hashlib.sha256(self.signing_payload() + bytes.fromhex(self.signature_hex or "00")).hexdigest()

    @property
    def spend_atoms(self) -> int:
        """What leaves the spendable balance when this is applied."""
        return self.fee_atoms + (self.atoms if self.kind == "bond" else 0)


def build_signed_bond(*, keypair: Keypair, from_address: str, kind: str, atoms: int, nonce: int,
                      fee_atoms: int) -> BondTx:
    tx = BondTx(kind=kind, from_address=from_address, atoms=atoms, fee_atoms=fee_atoms, nonce=nonce,
                public_key_hex=keypair.public_key_hex)
    tx.signature_hex = sign_message(keypair, tx.signing_payload()).hex()
    tx.txid = tx.compute_txid()
    check = verify_bond(tx)
    if not check.ok:
        raise ValueError(check.error)
    return tx


def verify_bond(tx: BondTx) -> TxValidationResult:
    if tx.kind not in KINDS:
        return TxValidationResult(False, "kind must be bond or unbond")
    if not is_valid_address(tx.from_address):
        return TxValidationResult(False, "invalid address")
    if tx.atoms <= 0:
        return TxValidationResult(False, "atoms must be positive")
    if tx.fee_atoms < 0:
        return TxValidationResult(False, "negative fee")
    try:
        if pubkey_hash(bytes.fromhex(tx.public_key_hex)) != address_payload(tx.from_address):
            return TxValidationResult(False, "public key does not match from_address")
    except (AddressError, ValueError) as exc:
        return TxValidationResult(False, str(exc))
    try:
        sig = bytes.fromhex(tx.signature_hex)
    except ValueError:
        return TxValidationResult(False, "malformed signature")
    if not sig or not verify_message(tx.public_key_hex, tx.signing_payload(), sig):
        return TxValidationResult(False, "bad signature")
    if not tx.txid or tx.compute_txid() != tx.txid:
        return TxValidationResult(False, "txid mismatch")
    return TxValidationResult(True)

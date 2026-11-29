"""PoUW job, result, and attestation schemas (JSON-serializable)."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    REJECTED = "rejected"
    SETTLED = "settled"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None  # None -> gateway DEFAULT_MODEL; "pouw-auto" -> largest live within budget
    messages: list[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 256
    stream: bool = False
    # Capacity market: user budget (optional). Matcher picks cheapest sufficient miner.
    max_price_atoms: int | None = None
    max_price_coins: float | None = None
    # Jump the queue (ROADMAP 4.11): extra paid on top of the price and burned
    # in full. When a miner has jobs waiting, the highest priority goes first.
    # It doesn't change work units, so it can't move block rewards.
    priority_atoms: int = Field(default=0, ge=0)
    priority_coins: float | None = Field(default=None, ge=0)


class InferenceJob(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model_id: str
    prompt: str
    temperature: float = 0.7
    max_tokens: int = 256
    created_at: float = Field(default_factory=time.time)
    escrow_atoms: int = 0
    requester: str = "gateway"
    status: JobStatus = JobStatus.PENDING
    # Work units per output token, set by the gateway from the registry
    # (GO-LIVE 3.8). Not part of the commitment; miners ignore it.
    work_weight: int = 1
    # Extra burned to jump the queue (ROADMAP 4.11); included in escrow_atoms.
    priority_atoms: int = 0

    def commitment(self) -> str:
        payload = {
            "job_id": self.job_id,
            "model_id": self.model_id,
            "prompt": self.prompt,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest()


class JobResult(BaseModel):
    job_id: str
    miner_id: str
    model_id: str
    output_text: str
    output_hash: str
    tokens_generated: int
    latency_ms: float
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    payout_address: str = ""  # the miner's own haruhi1 address

    @staticmethod
    def hash_output(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @classmethod
    def from_output(
        cls,
        *,
        job_id: str,
        miner_id: str,
        model_id: str,
        output_text: str,
        tokens_generated: int,
        latency_ms: float,
        metrics: dict[str, Any] | None = None,
        payout_address: str = "",
    ) -> JobResult:
        return cls(
            job_id=job_id,
            miner_id=miner_id,
            model_id=model_id,
            output_text=output_text,
            output_hash=cls.hash_output(output_text),
            tokens_generated=tokens_generated,
            latency_ms=latency_ms,
            metrics=metrics or {},
            payout_address=payout_address,
        )


class ValidatorVote(BaseModel):
    job_id: str
    validator_id: str
    accept: bool
    score: float
    reason: str = ""
    embedding_sim: float | None = None
    created_at: float = Field(default_factory=time.time)


class Attestation(BaseModel):
    job_id: str
    miner_id: str
    output_hash: str
    votes: list[ValidatorVote]
    quorum_passed: bool
    accept_ratio: float
    created_at: float = Field(default_factory=time.time)
    # Bound into work_root: who gets paid and how much work it counts as.
    payout_address: str = ""
    work_units: int = 0

    def work_root(self) -> str:
        return work_root_of(
            job_id=self.job_id,
            miner_id=self.miner_id,
            output_hash=self.output_hash,
            quorum_passed=self.quorum_passed,
            accept_ratio=self.accept_ratio,
            payout_address=self.payout_address,
            work_units=self.work_units,
        )


def work_root_of(
    *,
    job_id: str,
    miner_id: str,
    output_hash: str,
    quorum_passed: bool,
    accept_ratio: float,
    payout_address: str,
    work_units: int,
) -> str:
    """Hash of one attested job. The chain recomputes this from stored fields."""
    payload = {
        "job_id": job_id,
        "miner_id": miner_id,
        "output_hash": output_hash,
        "quorum_passed": quorum_passed,
        "accept_ratio": round(accept_ratio, 6),
        "payout_address": payout_address,
        "work_units": int(work_units),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


class RewardRecord(BaseModel):
    height: int
    job_id: str
    miner_id: str
    atoms: int
    work_root: str
    block_hash: str
    created_at: float = Field(default_factory=time.time)


class PouwCommitment(BaseModel):
    """Embedded in a block template for Phase 2 consensus."""

    job_id: str
    job_commitment: str
    output_hash: str
    work_root: str
    miner_id: str
    validator_ids: list[str]
    payout_address: str = ""
    work_units: int = 0
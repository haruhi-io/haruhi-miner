"""Capacity market wire types (shared by miner + gateway)."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    model_id: str
    size_class: str = "unknown"
    min_ram_gb: float = 0
    suggested_price_atoms_per_1k: int = 1000
    gguf_sha256: str | None = None
    description: str = ""
    sharding: str | None = None
    shard: dict[str, Any] | None = None
    # Where miners fetch the GGUF: {"repo": HF repo, "file": name, "size_bytes": n}.
    # gguf_sha256 pins the exact file; a mismatch is deleted and refused.
    download: dict[str, Any] | None = None
    # Work units per output token (GO-LIVE 3.8): a bigger model's token costs
    # and earns more. Rule: round(sqrt(total parameters in billions)), min 1.
    work_weight: int = Field(default=1, ge=1)


class ModelOffer(BaseModel):
    model_id: str
    gguf_sha256: str | None = None
    min_ram_gb: float = 0


class CapacityOffer(BaseModel):
    miner_id: str
    endpoint: str
    ram_gb: float
    # GPU memory the miner offloads layers into (N_GPU_LAYERS), 0 = CPU only.
    # Optional and additive: older miners and gateways ignore it. Hardware
    # stays open: a model may sit in RAM, VRAM, or split across both.
    vram_gb: float = 0
    models: list[ModelOffer] = Field(default_factory=list)
    price_atoms_per_1k_tokens: int = 50_000
    updated_at: float = Field(default_factory=time.time)
    share_gb: float = 0
    share_eligible: bool = False
    earns_share_coins: bool = False
    payout_address: str = ""  # where this miner's block-reward share goes
    # For sealed prompts: the miner's node key, and its X25519 encryption key
    # signed by that node key (proto/sealing.py), so a gateway can't swap it.
    node_pubkey: str = ""
    enc_pubkey: str = ""
    enc_sig: str = ""
    in_flight: int = 0  # jobs running or queued right now
    max_queue: int = 4  # waiting jobs allowed on top of the running ones
    parallel: int = 1  # jobs generated at the same time (continuous batching slots)

    @property
    def full(self) -> bool:
        return self.in_flight >= max(1, self.parallel) + self.max_queue

    @property
    def load(self) -> float:
        """Jobs per slot. 0 = idle; above 1 = requests are waiting."""
        return self.in_flight / max(1, self.parallel)

    def supports(self, model_id: str, min_ram_gb: float) -> bool:
        # RAM and VRAM both hold weights (llama.cpp splits layers across them).
        if self.ram_gb + self.vram_gb < min_ram_gb:
            return False
        return any(m.model_id == model_id for m in self.models)


class Quote(BaseModel):
    model_id: str  # the model that will actually run
    max_tokens: int
    miner_id: str
    endpoint: str
    price_atoms_per_1k_tokens: int
    quote_atoms: int
    ram_gb: float
    matched: bool = True
    reason: str = ""
    requested_model: str = ""  # what the user asked for (e.g. "pouw-auto")
    error: str = ""  # unknown_model | no_capacity | over_budget
    work_weight: int = 1  # the model's work units per output token
    payout_address: str = ""  # the chosen miner's own address (self-pay sends coins here)
    node_pubkey: str = ""  # the chosen miner's node key and signed encryption key (sealed prompts)
    enc_pubkey: str = ""
    enc_sig: str = ""


class QuoteRequest(BaseModel):
    model: str
    max_tokens: int = 256
    max_price_atoms: int | None = None
    max_price_coins: float | None = None
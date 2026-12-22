"""Capacity market wire types (shared by miner + gateway)."""

from __future__ import annotations

import re
import time
from typing import Any

from pydantic import BaseModel, Field, field_validator

# Uncatalogued weights are named by their file hash: "sha256:<64 lowercase hex>".
# A catalogued model is named by its catalog `model_id`. See
# docs/capacity-market.md, "Model ids".
MODEL_HASH_PREFIX = "sha256:"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def hash_model_id(sha256: str) -> str:
    """The model id that names exactly the weights with this SHA-256."""
    return MODEL_HASH_PREFIX + sha256.lower()


def model_hash_of(model_id: str) -> str | None:
    """The SHA-256 a `sha256:<hex>` model id names, or None for any other id."""
    if not isinstance(model_id, str) or not model_id.startswith(MODEL_HASH_PREFIX):
        return None
    digest = model_id[len(MODEL_HASH_PREFIX):]
    return digest if _HEX64.match(digest) else None


def offer_serves(models: list[Any], model_id: str, pin: str | None = None) -> bool:
    """Whether an offer's model list serves `model_id`. `models` holds
    ModelOffer objects or their dicts.

    * `sha256:<hex>`: some entry declares exactly that hash. The name is ignored.
    * any other id: an entry has that name, and when the catalog pins a hash
      (`pin`), the entry declares no hash or the same one. A declared hash that
      differs from the pin is another build: it never stands in.
    """
    want = model_hash_of(model_id)
    pin = pin.lower() if pin else None
    for m in models:
        name = m.get("model_id") if isinstance(m, dict) else m.model_id
        h = m.get("gguf_sha256") if isinstance(m, dict) else m.gguf_sha256
        h = h.lower() if isinstance(h, str) and h else None
        if want is not None:
            if h == want:
                return True
        elif name == model_id and (pin is None or h is None or h == pin):
            return True
    return False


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
    # Work units per output token: a bigger model's token costs
    # and earns more. Rule: round(sqrt(total parameters in billions)), min 1.
    work_weight: int = Field(default=1, ge=1)
    # What jobs it serves: "text" (chat) or "embed" (embeddings, docs/BUILDERS.md).
    job_kind: str = "text"
    # How it writes tool calls ("hermes", "harmony"); None: it can't take tools.
    tool_format: str | None = None


class ModelOffer(BaseModel):
    model_id: str  # a label; for uncatalogued weights only the hash names them
    # SHA-256 of the weights file this miner loaded. Required for a model that
    # is not in the gateway's catalog: it is what a payer asks for.
    gguf_sha256: str | None = None
    min_ram_gb: float = 0

    @field_validator("gguf_sha256")
    @classmethod
    def _hex_hash(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        v = v.strip().lower()
        if not _HEX64.match(v):
            raise ValueError("gguf_sha256 must be 64 hex characters")
        return v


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

    def supports(self, model_id: str, min_ram_gb: float, pin: str | None = None) -> bool:
        # RAM and VRAM both hold weights (llama.cpp splits layers across them).
        if self.ram_gb + self.vram_gb < min_ram_gb:
            return False
        return offer_serves(self.models, model_id, pin)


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
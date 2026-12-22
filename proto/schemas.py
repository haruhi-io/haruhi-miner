"""PoUW job, result, and attestation schemas (JSON-serializable)."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# The only job kinds a node accepts in a block. A constant, not an
# environment setting: adding a kind is a code release that node operators
# choose to run. "embed": embeddings (docs/BUILDERS.md).
ACCEPTED_JOB_KINDS = frozenset({"text", "embed"})
DEFAULT_JOB_KIND = "text"


def job_kind_accepted(kind: object) -> bool:
    """True only for a string this network will mine, judge and pay for."""
    return type(kind) is str and kind in ACCEPTED_JOB_KINDS


# Kind-specific parameters, always in the commitment. Text jobs use {}.
# `image_sha256` is the hash of the exact image bytes for a later vision kind.
# Unknown keys are refused so a reveal can't put free-form
# data on chain.
ALLOWED_JOB_PARAM_KEYS = frozenset({"image_sha256"})
_HEX64 = frozenset("0123456789abcdef")


def canonical_job_params(params: object) -> dict[str, str]:
    """Strictly typed kind parameters, or TypeError / ValueError."""
    if params is None:
        params = {}
    if type(params) is not dict:
        raise TypeError("job params must be an object")
    out: dict[str, str] = {}
    for key, value in params.items():
        if type(key) is not str or key not in ALLOWED_JOB_PARAM_KEYS:
            raise ValueError(f"unknown job param {key!r}")
        if key == "image_sha256":
            if type(value) is not str or len(value) != 64 or any(c not in _HEX64 for c in value):
                raise ValueError("params.image_sha256 must be 64 lowercase hex characters")
            out[key] = value
    return out


def job_accepted(kind: object, params: object = None) -> bool:
    """True only for work this network will mine, judge and pay for."""
    if not job_kind_accepted(kind):
        return False
    try:
        canon = canonical_job_params(params)
    except (TypeError, ValueError):
        return False
    # Text and embedding jobs carry no image and no other kind parameters.
    return kind in ("text", "embed") and canon == {}


def billable_units(job_kind: str, tokens: int, work_weight: int) -> int:
    """Work units of a job: tokens (output tokens for text, input tokens for
    embeddings) at the model's weight. Embedding a token costs a fraction of
    generating one, so embeddings count one unit per EMBED_TOKENS_PER_UNIT."""
    from proto.chat import embed_units

    weight = max(1, int(work_weight))
    if job_kind == "embed":
        return embed_units(tokens) * weight
    return max(1, int(tokens)) * weight


class JobStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    REJECTED = "rejected"
    SETTLED = "settled"


class ChatMessage(BaseModel):
    role: str = Field(description="`system`, `user`, `assistant` or `tool`.")
    content: str | None = Field(default=None, description="The message text.")
    tool_calls: list[dict[str, Any]] | None = Field(
        default=None, description="Assistant messages: the tool calls it made (OpenAI format).")
    tool_call_id: str | None = Field(default=None, description="Tool messages: the call this answers.")
    name: str | None = Field(default=None, description="Tool messages: the function's name (optional).")


def prompt_from_messages(messages: list[Any], tools: Any = None, tool_choice: Any = None,
                         response_format: Any = None) -> str:
    """The prompt a chat job commits to (proto/chat.py): canonical JSON of the
    messages and options. Self-pay wallets rebuild it to check what they sign."""
    from proto.chat import chat_prompt

    return chat_prompt(messages, tools, tool_choice, response_format)


_CHAT_EXAMPLE = {
    "model": "pouw-cpu-8b",
    "messages": [{"role": "user", "content": "What is proof of useful work?"}],
    "max_tokens": 64,
    "max_price_coins": 1,
}


class ChatCompletionRequest(BaseModel):
    model_config = {"json_schema_extra": {"examples": [_CHAT_EXAMPLE]}}

    # None -> gateway DEFAULT_MODEL; "pouw-auto" -> largest live within budget
    model: str | None = Field(
        default=None,
        description="A model id from `GET /v1/models`: a catalog id, or `sha256:<64 hex>` for the "
        "exact weights file (any model, catalogued or not). Omit it for the gateway's default model; "
        "`pouw-auto` picks the largest catalogued model live right now that fits your budget.",
    )
    messages: list[ChatMessage] = Field(description="The conversation so far, oldest first.")
    temperature: float = Field(default=0.7, ge=0, le=2, description="Sampling temperature, 0 to 2.")
    max_tokens: int = Field(
        default=256, ge=1, le=4096, description="Most output tokens to generate. The price is for this many."
    )
    stream: bool = Field(default=False, description="Unused here: `/run` takes `stream`.")
    tools: list[dict[str, Any]] | None = Field(
        default=None, description="OpenAI function tools the model may call. Only models with a `tool_format` "
        "in `GET /v1/models` take them.")
    tool_choice: Any = Field(default=None, description="`auto` (default with tools) or `none`.")
    response_format: dict[str, Any] | None = Field(
        default=None, description="`{\"type\": \"json_object\"}` or `{\"type\": \"json_schema\", "
        "\"json_schema\": {\"name\", \"schema\"}}`: the answer is one JSON object, and validators reject one "
        "that doesn't parse or match the schema.")
    # Capacity market: user budget (optional). Matcher picks cheapest sufficient miner.
    max_price_atoms: int | None = Field(
        default=None, description="Budget in atoms (1 HRH = 100,000,000 atoms). Refused with 402 if the job costs more."
    )
    max_price_coins: float | None = Field(default=None, description="The same budget in HRH.")
    # Jump the queue: extra paid on top of the price and burned
    # in full. When a miner has jobs waiting, the highest priority goes first.
    # It doesn't change work units, so it can't move block rewards.
    priority_atoms: int = Field(
        default=0, ge=0,
        description="Extra atoms paid on top and burned in full. When a miner has jobs waiting, "
        "the highest priority goes first.",
    )
    priority_coins: float | None = Field(default=None, ge=0, description="The same priority in HRH.")


class InferenceJob(BaseModel):
    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    # What kind of work this is. Only "text" is accepted.
    # Always in the commitment, so a payment and every vote cover it.
    job_kind: str = DEFAULT_JOB_KIND
    # Kind-specific parameters. Always in the commitment. Text jobs use {}.
    params: dict[str, Any] = Field(default_factory=dict)
    model_id: str
    prompt: str
    temperature: float = 0.7
    max_tokens: int = 256
    created_at: float = Field(default_factory=time.time)
    escrow_atoms: int = 0
    requester: str = "gateway"
    status: JobStatus = JobStatus.PENDING
    # Work units per output token, set by the gateway from its catalog;
    # 1 for an uncatalogued model. Not part of the commitment;
    # miners ignore it.
    work_weight: int = 1
    # Extra burned to jump the queue; included in escrow_atoms.
    priority_atoms: int = 0
    # Sealed prompt (proto/sealing.py): `prompt` stays empty, the gateway
    # relays ciphertext, and the commitment covers prompt_sha256 instead.
    prompt_sha256: str = ""
    sealed_prompt: str = ""  # ChaCha20-Poly1305 ciphertext under a fresh key K
    prompt_key: str = ""  # K sealed to the miner's encryption key
    # The chain-drawn committee the miner seals K to after answering:
    # [{validator_id, validator_pubkey, enc_pubkey, enc_sig}]
    committee: list[dict[str, Any]] = Field(default_factory=list)
    # The block whose hash draws this job's validators (chain/committee.py).
    # Part of the commitment, so the draw is fixed when the job is made.
    seed_height: int = -1
    # Sampling seed, chosen by the gateway and part of the commitment: with it
    # the miner samples by the public rule and records a logit trace
    # (proto/trace.py), so its work can be spot-checked. -1 = untraced.
    sample_seed: int = -1
    # A reveal request, not a job to run: the miner answers with the trace
    # leaves of `reveal_job_id` at `reveal_positions` (in the result's metrics).
    reveal_job_id: str = ""
    reveal_positions: list[int] = Field(default_factory=list)
    # The asker reads the answer as it is written: the miner posts it to
    # /v1/miner/chunk while generating (docs/latency.md). Not part of the
    # commitment; older miners ignore it and answer whole.
    stream: bool = False

    def commitment(self) -> str:
        """Hash of the job. With a seed block: hash(inner commitment, seed
        height), which the chain can recompute (proto/signing.py bind_seed)."""
        inner = self.inner_commitment()
        if self.seed_height < 0:
            return inner
        from proto.signing import bind_seed

        return bind_seed(inner, self.seed_height)

    def inner_commitment(self) -> str:
        """Over the prompt's hash and the public parameters, so the chain can
        recompute it from a spot-check reveal without seeing the prompt."""
        return job_inner_commitment(
            job_id=self.job_id, job_kind=self.job_kind, model_id=self.model_id,
            prompt_sha256=self.prompt_sha256 or hashlib.sha256(self.prompt.encode("utf-8")).hexdigest(),
            temperature=self.temperature, max_tokens=self.max_tokens, sample_seed=self.sample_seed,
            params=self.params,
        )

    def public_params(self) -> dict[str, Any]:
        """Everything in the commitment but the prompt itself."""
        return {
            "job_kind": self.job_kind,
            "model_id": self.model_id,
            "prompt_sha256": self.prompt_sha256 or hashlib.sha256(self.prompt.encode("utf-8")).hexdigest(),
            "temperature": self.temperature, "max_tokens": self.max_tokens, "sample_seed": self.sample_seed,
            "params": canonical_job_params(self.params),
        }

    def opened(self, prompt: str) -> "InferenceJob":
        """A copy holding the decrypted prompt, for running or judging it.
        Raises ValueError unless it is the prompt the job committed to."""
        from proto.sealing import prompt_sha256

        if prompt_sha256(prompt) != self.prompt_sha256:
            raise ValueError("decrypted prompt does not match the job's prompt_sha256")
        return self.model_copy(update={"prompt": prompt})


def job_inner_commitment(*, job_id: str, job_kind: str, model_id: str, prompt_sha256: str, temperature: float,
                         max_tokens: int, sample_seed: int = -1, params: object = None) -> str:
    payload: dict[str, Any] = {
        "job_id": job_id, "job_kind": job_kind, "model_id": model_id, "prompt_sha256": prompt_sha256,
        "temperature": float(temperature), "max_tokens": int(max_tokens),
        "params": canonical_job_params(params),
    }
    if sample_seed >= 0:
        payload["sample_seed"] = int(sample_seed)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


class JobResult(BaseModel):
    job_id: str
    miner_id: str
    model_id: str
    job_kind: str = DEFAULT_JOB_KIND
    output_text: str
    output_hash: str
    tokens_generated: int
    latency_ms: float
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    payout_address: str = ""  # the miner's own haruhi1 address
    # Signed receipt (proto/signing.py): the miner's node key over the job,
    # the answer's hash, the token count and the payout address.
    job_commitment: str = ""
    miner_pubkey: str = ""
    miner_sig: str = ""
    # Sealed prompts: the prompt key K sealed to each validator (by address).
    sealed_keys: dict[str, str] = Field(default_factory=dict)
    # Commitment to the logit trace (proto/trace.py), signed in the receipt.
    trace_root: str = ""
    trace_len: int = 0
    # The payout address's own signature authorising this node key to mine for
    # it (proto/signing.py miner_auth_message).
    payout_pubkey: str = ""
    payout_sig: str = ""

    @staticmethod
    def hash_output(text: str) -> str:
        """SHA-256 of the output's bytes. For text that is its UTF-8."""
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
        job_kind: str = DEFAULT_JOB_KIND,
    ) -> JobResult:
        return cls(
            job_id=job_id,
            miner_id=miner_id,
            model_id=model_id,
            job_kind=job_kind,
            output_text=output_text,
            output_hash=cls.hash_output(output_text),
            tokens_generated=tokens_generated,
            latency_ms=latency_ms,
            metrics=metrics or {},
            payout_address=payout_address,
        )

    def receipt_message(self) -> bytes:
        from proto.signing import result_message

        return result_message(
            job_id=self.job_id, job_commitment=self.job_commitment, job_kind=self.job_kind,
            model_id=self.model_id, output_hash=self.output_hash, tokens_generated=self.tokens_generated,
            payout_address=self.payout_address, trace_root=self.trace_root, trace_len=self.trace_len,
        )

    def sign(self, key: Any, job_commitment: str) -> "JobResult":
        """Sign as the miner (key: its node identity). Returns self."""
        from proto.signing import miner_id_of, sign_with

        self.job_commitment = job_commitment
        self.miner_pubkey, self.miner_sig = sign_with(key, self.receipt_message())
        self.miner_id = miner_id_of(self.miner_pubkey)
        return self

    def receipt_ok(self) -> bool:
        from proto.signing import miner_id_of, verify

        return (
            self.output_hash == self.hash_output(self.output_text)
            and self.miner_id == miner_id_of(self.miner_pubkey)
            and verify(self.miner_pubkey, self.receipt_message(), self.miner_sig)
        )


class ValidatorVote(BaseModel):
    job_id: str
    validator_id: str
    accept: bool
    score: float
    reason: str = ""
    embedding_sim: float | None = None
    created_at: float = Field(default_factory=time.time)
    # Signed vote (proto/signing.py): the validator's wallet key over the job,
    # the answer's hash and the verdict. validator_id is then its address.
    job_commitment: str = ""
    output_hash: str = ""
    seed_height: int = -1
    validator_pubkey: str = ""
    signature: str = ""
    # Set on an audit vote (a dispute): who gets the disputer's share.
    audit_beneficiary: str = ""
    # Set on a spot-check vote: `accept` then means "the trace matches the model".
    spot_positions: list[int] = Field(default_factory=list)
    trace_root: str = ""
    miner_pubkey: str = ""

    def vote_message(self) -> bytes:
        from proto.signing import audit_message, spot_message, vote_message

        if self.spot_positions:
            return spot_message(job_id=self.job_id, job_commitment=self.job_commitment,
                                output_hash=self.output_hash, trace_root=self.trace_root,
                                positions=self.spot_positions, match=self.accept,
                                beneficiary=self.audit_beneficiary, miner_pubkey=self.miner_pubkey)
        if self.audit_beneficiary:
            return audit_message(job_id=self.job_id, job_commitment=self.job_commitment,
                                 output_hash=self.output_hash, accept=self.accept,
                                 beneficiary=self.audit_beneficiary)
        return vote_message(job_id=self.job_id, job_commitment=self.job_commitment,
                            output_hash=self.output_hash, accept=self.accept, seed_height=self.seed_height)

    def sign(self, keypair: Any, job_commitment: str, output_hash: str, seed_height: int = -1,
             audit_beneficiary: str = "", spot_positions: list[int] | None = None, trace_root: str = "",
             miner_pubkey: str = "") -> "ValidatorVote":
        from proto.signing import sign_with, validator_address

        self.job_commitment, self.output_hash = job_commitment, output_hash
        self.seed_height, self.audit_beneficiary = int(seed_height), audit_beneficiary
        self.spot_positions = [int(p) for p in spot_positions or []]
        self.trace_root, self.miner_pubkey = trace_root, miner_pubkey
        self.validator_pubkey, self.signature = sign_with(keypair, self.vote_message())
        self.validator_id = validator_address(self.validator_pubkey)
        return self

    def signature_ok(self) -> bool:
        from proto.signing import validator_address, verify

        try:
            addr = validator_address(self.validator_pubkey)
        except ValueError:
            return False
        return self.validator_id == addr and verify(self.validator_pubkey, self.vote_message(), self.signature)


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
    job_kind: str = DEFAULT_JOB_KIND
    # Proof the chain checks itself once signed work is active:
    # the miner's signed receipt and the block whose hash drew the committee.
    job_commitment: str = ""
    job_inner: str = ""  # the commitment without its seed height (bind_seed)
    trace_root: str = ""  # the miner's logit trace commitment (proto/trace.py)
    trace_len: int = 0
    payout_pubkey: str = ""  # the payout address authorising the miner key
    payout_sig: str = ""
    model_id: str = ""
    tokens_generated: int = 0
    miner_pubkey: str = ""
    miner_sig: str = ""
    seed_height: int = -1

    def work_root(self) -> str:
        return work_root_of(
            job_id=self.job_id,
            miner_id=self.miner_id,
            output_hash=self.output_hash,
            quorum_passed=self.quorum_passed,
            accept_ratio=self.accept_ratio,
            payout_address=self.payout_address,
            work_units=self.work_units,
            job_kind=self.job_kind,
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
    job_kind: str,
) -> str:
    """Hash of one attested job. The chain recomputes this from stored fields.

    `work_units` is the billable units of the job's kind. For text that is
    output tokens, capped at `max_tokens`, times the work weight.
    """
    if type(job_kind) is not str:
        raise TypeError("job_kind must be a string")
    payload = {
        "job_id": job_id,
        "miner_id": miner_id,
        "output_hash": output_hash,
        "quorum_passed": quorum_passed,
        "accept_ratio": round(accept_ratio, 6),
        "payout_address": payout_address,
        "work_units": int(work_units),
        "job_kind": job_kind,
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
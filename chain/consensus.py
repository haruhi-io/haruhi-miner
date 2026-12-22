"""Phase 2: PoUW coinbase eligibility rules (reference implementation)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from chain.emission import reward_atoms
from proto.schemas import Attestation, PouwCommitment


@dataclass
class BlockTemplate:
    height: int
    prev_hash: str
    commitment: PouwCommitment
    coinbase_atoms: int
    timestamp: float


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)


class PouwBlockValidator:
    """Enforces: valid AI attestation required to claim coinbase."""

    def __init__(
        self,
        activation_height: int = 0,
        seen_job_ids: set[str] | None = None,
    ) -> None:
        self.activation_height = activation_height
        self.seen_job_ids = seen_job_ids if seen_job_ids is not None else set()

    def validate(
        self,
        block: BlockTemplate,
        attestation: Attestation | None,
        record: bool = True,
    ) -> ValidationResult:
        """`record`: add the job id to `seen_job_ids` when valid. A node
        checking a job for its pool passes False: that set must hold only jobs
        already in a block, or a peer's block carrying a job this node also
        has waiting looks like a replay and the node stops following."""
        errors: list[str] = []
        if block.height < self.activation_height:
            return ValidationResult(valid=True, errors=[])

        if attestation is None:
            return ValidationResult(False, ["missing attestation after PoUW activation"])

        c = block.commitment
        if c.job_id != attestation.job_id:
            errors.append("job_id mismatch")
        if c.miner_id != attestation.miner_id:
            errors.append("miner_id mismatch")
        if c.output_hash != attestation.output_hash:
            errors.append("output_hash mismatch")
        if c.work_root != attestation.work_root():
            errors.append("work_root mismatch")
        if not attestation.quorum_passed:
            errors.append("quorum did not pass")
        if c.job_id in self.seen_job_ids:
            errors.append("job_id replay")

        expected = reward_atoms(block.height)
        if block.coinbase_atoms != expected:
            errors.append(f"coinbase_atoms {block.coinbase_atoms} != emission {expected}")

        if len(c.validator_ids) < 2:  # two thirds of the smallest committee (3)
            errors.append("validator committee too small")

        vote_ids = {v.validator_id for v in attestation.votes}
        if not set(c.validator_ids).issubset(vote_ids) and attestation.votes:
            # Allow commitment to list the accepting subset
            missing = set(c.validator_ids) - vote_ids
            if missing:
                errors.append(f"unknown validators in commitment: {sorted(missing)}")

        valid = not errors
        if valid and record:
            self.seen_job_ids.add(c.job_id)
        return ValidationResult(valid=valid, errors=errors)

    def validate_chain(
        self,
        blocks: Iterable[tuple[BlockTemplate, Attestation]],
    ) -> ValidationResult:
        for block, att in blocks:
            result = self.validate(block, att)
            if not result.valid:
                return result
        return ValidationResult(valid=True)
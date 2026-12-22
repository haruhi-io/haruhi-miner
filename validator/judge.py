"""Asymmetric verification: cheap checks that catch filler, not correct answers.

A validator can't re-run the model (that's spot checks), so it
looks for what junk actually looks like:

* hard rejects: wrong job or hash, an empty answer, character garbage
* penalties: echoing the prompt back, looping text, the same long answer
  already given to a different prompt (a canned reply), and a long answer
  that shares no meaningful word with the prompt (off-topic)

What it does not do any more: penalize an answer for being short or for not
repeating the prompt's words. "Red.", "391", a haiku or a Japanese
translation is a correct answer. Words count in any script.

An echo is an answer that reproduces most of the prompt with almost nothing
new. Reusing the prompt's words is not an echo: a faithful summary or a quote
of one clause uses the prompt's own words but covers only part of it, and
passes (it used to fail when fewer than 15% of its words were new).

Known limits: a short, on-topic non-answer ("Sure, here it is.") passes, and
so does a verbatim copy of under 60% of a long prompt. Only re-running the
job catches those.

Structured answers (docs/BUILDERS.md) are checked for their shape instead:
a JSON-mode answer must be one JSON object matching the job's schema; a
tool call must name a declared tool, carry the id its position gives, and
have arguments matching the tool's schema; an embedding answer must be one
unit vector per input, and is recomputed when this machine holds the model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, OrderedDict
from typing import Any

from proto.chat import (
    ChatError, decode_embeddings, parse_chat, parse_embed, read_tool_output, schema_errors, tool_call_id,
)
from proto.chat import cosine as emb_cosine
from proto.schemas import Attestation, InferenceJob, JobResult, ValidatorVote, job_accepted

# A recomputed embedding must be at least this close to the miner's (docs/BUILDERS.md).
EMBED_MIN_COSINE = float(os.getenv("EMBED_MIN_COSINE", "0.99"))
_WORD = re.compile(r"\w+", re.UNICODE)
_ROLE = re.compile(r"^\s*(system|user|assistant)\s*:\s*", re.IGNORECASE | re.MULTILINE)
# Too common to show that an answer is on topic.
_STOP = frozenset(
    "a an and are as at be but by can do for from has have how i if in is it its me my no not of on "
    "or our so that the their them then there these they this to us was we what when where which "
    "who why will with you your".split()
)
_CANNED_MIN_CHARS = 80  # shorter answers repeat honestly ("Paris.", "Yes.")
# Short creative answers often share no word with the prompt (a story "about a
# migrating bird" that only says "swallow"); live testnet rejected one at 60.
_OFF_TOPIC_MIN_WORDS = 150
_ECHO_NEW_MAX = 0.15      # an echo adds fewer than this share of new words...
_ECHO_COVERAGE_MIN = 0.6  # ...and reproduces at least this share of the prompt's word trigrams


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _content(words: list[str]) -> set[str]:
    return {w for w in words if w not in _STOP and not w.isdigit()}


def _coverage(prompt_words: list[str], words: list[str], n: int = 3) -> float:
    """Share of the prompt's word n-grams that also appear in the answer: how
    much of the prompt the answer reproduces, in its own order."""
    n = min(n, len(prompt_words))
    if n == 0:
        return 0.0
    grams = [tuple(prompt_words[i:i + n]) for i in range(len(prompt_words) - n + 1)]
    have = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
    return sum(1 for g in grams if g in have) / len(grams)


def _user_text(prompt: str) -> str:
    """The text of a job's messages (proto/chat.py), for the word checks."""
    try:
        return parse_chat(prompt).text()
    except ChatError:
        return prompt


def _embed(text: str, dim: int = 64) -> list[float]:
    """Bag-of-words style pseudo-embedding (no heavy deps)."""
    vec = [0.0] * dim
    for tok in _tokenize(text):
        h = int(hashlib.sha256(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _repetition(words: list[str]) -> float:
    """Share of word trigrams that are repeats (0 = all distinct)."""
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


class _Unsound(Exception):
    """What the validator was shown doesn't hang together (the text isn't
    the hash, the receipt isn't the job's, the prompt can't be read). It
    answers "no" but signs nothing: a signature would be over a hash it can't
    vouch for, and could be replayed as a vote about the real answer."""


class JudgeValidator:
    def __init__(
        self,
        validator_id: str | None = None,
        min_similarity: float = 0.05,
        min_chars: int = 24,  # kept for compatibility; short answers are no longer penalized
        memory: int = 5000,
        keypair=None,  # haruhi_wallet.keys.Keypair: sign votes as that address
        checker=None,  # MinerWorker.spot_check: recompute logits with this machine's model
        embedder=None,  # (model_id, inputs) -> vectors | None: recompute embeddings (docs/BUILDERS.md)
    ) -> None:
        self.keypair = keypair
        self.checker = checker
        self.embedder = embedder
        if keypair is not None:
            from proto.signing import validator_address

            validator_id = validator_address(keypair.public_key_hex)
        self.validator_id = validator_id or os.getenv("VALIDATOR_ID", "validator-1")
        self.min_similarity = float(os.getenv("MIN_SIMILARITY", min_similarity))
        self.min_chars = int(os.getenv("MIN_CHARS", min_chars))
        # Recent long answers -> the prompt they answered, to spot canned replies.
        self._seen: OrderedDict[str, str] = OrderedDict()
        self._memory = max(0, int(memory))
        # One verdict per job and answer, so this key never signs both ways.
        self._verdicts: OrderedDict[tuple[str, str, str], bool] = OrderedDict()

    def _vote(self, job: InferenceJob, accept: bool, score: float, reason: str,
              sim: float | None = None) -> ValidatorVote:
        return ValidatorVote(job_id=job.job_id, validator_id=self.validator_id, accept=accept,
                             score=max(0.0, min(1.0, score)), reason=reason, embedding_sim=sim)

    def _open(self, job: InferenceJob, result: JobResult) -> InferenceJob:
        """The job with its sealed prompt decrypted with this validator's key."""
        if self.keypair is None:
            raise RuntimeError("this validator has no key")
        from cryptography.exceptions import InvalidTag

        from proto.sealing import decrypt_prompt, enc_private_for, open_sealed

        sealed = result.sealed_keys.get(self.validator_id)
        if not sealed:
            raise KeyError("the miner didn't seal the prompt key to this validator")
        try:
            k = open_sealed(enc_private_for(self.keypair), sealed)
            return job.opened(decrypt_prompt(job.sealed_prompt, k))
        except InvalidTag as exc:
            raise ValueError("prompt doesn't decrypt") from exc

    def enc_key(self) -> dict[str, str] | None:
        """This validator's published encryption key (for sealed prompts)."""
        if self.keypair is None:
            return None
        from proto.sealing import publish_enc_key

        pub, sig = publish_enc_key(self.keypair)
        return {"validator_id": self.validator_id, "validator_pubkey": self.keypair.public_key_hex,
                "enc_pubkey": pub, "enc_sig": sig}

    def _canned(self, text: str, prompt: str) -> bool:
        """True if this long answer was already given to a different prompt."""
        if len(text) < _CANNED_MIN_CHARS or not self._memory:
            return False
        key = hashlib.sha256(" ".join(_tokenize(text)).encode()).hexdigest()
        asked = hashlib.sha256(" ".join(_tokenize(prompt)).encode()).hexdigest()
        before = self._seen.get(key)
        self._seen[key] = asked
        self._seen.move_to_end(key)
        while len(self._seen) > self._memory:
            self._seen.popitem(last=False)
        return before is not None and before != asked

    def evaluate(self, job: InferenceJob, result: JobResult) -> ValidatorVote:
        vote, sound = self._decide(job, result)
        if self.keypair is not None and sound:
            # Always the seed the job itself commits to, never one handed over
            # separately: that is what stops a gateway re-rolling the committee.
            vote.sign(self.keypair, job.commitment(), result.output_hash, seed_height=job.seed_height)
        return vote

    def audit(self, job: InferenceJob, result: JobResult, beneficiary: str) -> ValidatorVote:
        """Re-judge a disputed job. Signed as an audit vote, which can only be
        used in a dispute paying `beneficiary`."""
        vote, sound = self._decide(job, result, audit=True)
        if self.keypair is not None and sound:
            vote.sign(self.keypair, job.commitment(), result.output_hash, audit_beneficiary=beneficiary)
        return vote

    def spot(self, job: InferenceJob, result: JobResult, beneficiary: str, spot: dict) -> ValidatorVote | None:
        """A spot-check verdict on the revealed positions of the miner's trace
        (proto/trace.py), or None to abstain. It abstains unless the miner's
        signed receipt commits to this trace and the reveal carries the same
        key's signature: a verdict is only ever about what the miner itself
        put its name to. Without the model it can still vote on a reveal that
        is malformed or breaks the sampling rule."""
        from proto.signing import reveal_signed_ok
        from proto.trace import check_reveal

        if self.keypair is None:
            return None
        try:
            positions = [int(p) for p in spot["positions"]]
            root, length = str(spot["trace_root"]), int(spot["trace_len"])
            if not positions:
                return None
            reveal = spot["reveal"]
            if (result.job_id != job.job_id or JobResult.hash_output(result.output_text) != result.output_hash
                    or result.job_commitment != job.commitment() or not result.receipt_ok()
                    or result.trace_root != root or result.trace_len != length
                    or not reveal_signed_ok(reveal, job.job_id, root, positions, result.miner_pubkey)):
                return None
            if job.prompt_sha256 and not job.prompt:
                return None
            if self.checker is not None:
                match, why = self.checker(job, result.output_text, reveal, root, length, positions,
                                          result.tokens_generated)
            else:
                why = check_reveal(reveal, root, length, positions, job.temperature, job.sample_seed)
                match = False if why else None
        except (KeyError, TypeError, ValueError):
            return None
        if match is None:
            return None
        key = (job.job_id, job.commitment(), f"spot|{root}|{positions}")
        match = self._verdicts.setdefault(key, bool(match))
        vote = self._vote(job, match, 1.0 if match else 0.0, why)
        return vote.sign(self.keypair, job.commitment(), result.output_hash, audit_beneficiary=beneficiary,
                         spot_positions=positions, trace_root=root, miner_pubkey=result.miner_pubkey)

    def _decide(self, job: InferenceJob, result: JobResult, audit: bool = False) -> tuple[ValidatorVote, bool]:
        """(verdict, whether it may be signed). Unsound input gets an
        unsigned "no" (see _Unsound)."""
        try:
            vote = self._judge(job, result, audit)
        except _Unsound as exc:
            return self._vote(job, False, 0.0, str(exc)), False
        key = (job.job_id, job.commitment(), result.output_hash)
        if key in self._verdicts:
            vote.accept = self._verdicts[key]
        else:
            self._verdicts[key] = vote.accept
            while len(self._verdicts) > 50_000:
                self._verdicts.popitem(last=False)
        return vote, True

    def _judge(self, job: InferenceJob, result: JobResult, audit: bool = False) -> ValidatorVote:
        if not job_accepted(job.job_kind, job.params):
            return self._vote(job, False, 0.0, f"this network only judges text jobs, not {job.job_kind!r}")
        if result.job_kind != job.job_kind:
            raise _Unsound("job_kind mismatch")
        if result.job_id != job.job_id:
            raise _Unsound("job_id mismatch")
        if JobResult.hash_output(result.output_text) != result.output_hash:
            raise _Unsound("output_hash mismatch")
        if not audit and result.miner_sig and (
                result.job_commitment != job.commitment() or not result.receipt_ok()):
            raise _Unsound("miner receipt does not match the job")
        if job.prompt_sha256 and not job.prompt:
            try:
                job = self._open(job, result)
            except (KeyError, ValueError, RuntimeError) as exc:
                raise _Unsound(f"can't read the sealed prompt: {exc}") from exc
        if job.job_kind == "embed":
            return self._judge_embed(job, result)
        try:
            cp = parse_chat(job.prompt)
        except ChatError as exc:
            return self._vote(job, False, 0.0, f"the prompt is not a valid chat request: {exc}")
        text = result.output_text.strip()
        if cp.uses_tools:
            parsed = read_tool_output(result.output_text)
            if parsed is None:
                return self._vote(job, False, 0.0, "a tool job's answer must be its tool-format JSON")
            content, calls = parsed
            if calls:
                return self._judge_calls(job, cp, calls)
            text = content.strip()
        if cp.json_mode:
            return self._judge_json(job, cp, text)
        return self._judge_text(job, text, cp.text())

    def _judge_calls(self, job: InferenceJob, cp: Any, calls: list[Any]) -> ValidatorVote:
        tools = {t["function"]["name"]: t["function"] for t in cp.tools}
        for i, c in enumerate(calls):
            if not isinstance(c, dict) or set(c) != {"id", "name", "arguments"}:
                return self._vote(job, False, 0.0, f"tool call {i} is malformed")
            if c["id"] != tool_call_id(job.prompt, i):
                return self._vote(job, False, 0.0, f"tool call {i} doesn't have the id its position gives")
            fn = tools.get(c["name"])
            if fn is None:
                return self._vote(job, False, 0.0, f"tool call {i} names {c['name']!r}, which isn't a declared tool")
            try:
                args = json.loads(c["arguments"])
            except (TypeError, ValueError):
                args = None
            if not isinstance(args, dict):
                return self._vote(job, False, 0.0, f"tool call {i}'s arguments aren't a JSON object")
            errs = schema_errors(args, fn.get("parameters"))
            if errs:
                return self._vote(job, False, 0.2, f"tool call {i}'s arguments don't match its schema: {errs[0]}")
        return self._vote(job, True, 1.0, "ok: tool calls")

    def _judge_json(self, job: InferenceJob, cp: Any, text: str) -> ValidatorVote:
        try:
            value = json.loads(text)
        except ValueError:
            return self._vote(job, False, 0.0, "JSON mode: the answer is not valid JSON")
        if not isinstance(value, dict):
            return self._vote(job, False, 0.0, "JSON mode: the answer is not one JSON object")
        errs = schema_errors(value, cp.schema)
        if errs:
            return self._vote(job, False, 0.2, f"JSON mode: the answer doesn't match the schema: {errs[0]}")
        words = _tokenize(text)
        if len(words) >= 30 and _repetition(words) > 0.5:
            return self._vote(job, False, 0.4, "repetitive (looping) text")
        return self._vote(job, True, 1.0, "ok: JSON")

    def _judge_embed(self, job: InferenceJob, result: JobResult) -> ValidatorVote:
        try:
            inputs = parse_embed(job.prompt)
            vectors = decode_embeddings(result.output_text)
        except ChatError as exc:
            return self._vote(job, False, 0.0, f"embedding job: {exc}")
        if len(vectors) != len(inputs):
            return self._vote(job, False, 0.0, f"{len(vectors)} vectors for {len(inputs)} inputs")
        dims = {len(v) for v in vectors}
        if len(dims) != 1 or not 1 <= dims.pop() <= 8192:
            return self._vote(job, False, 0.0, "the vectors must all have one length, 1 to 8192")
        for v in vectors:
            if abs(math.sqrt(sum(x * x for x in v)) - 1.0) > 0.01:
                return self._vote(job, False, 0.0, "the vectors must be unit length")
        seen: dict[str, list[float]] = {}
        for text, v in zip(inputs, vectors):
            if text in seen and emb_cosine(seen[text], v) < 0.9999:
                return self._vote(job, False, 0.0, "the same input got different vectors")
            seen.setdefault(text, v)
        if len(seen) > 1 and len({tuple(v) for v in seen.values()}) == 1:
            return self._vote(job, False, 0.0, "different inputs got the same vector")
        if result.tokens_generated > job.max_tokens:
            return self._vote(job, False, 0.0, "more input tokens billed than were paid for")
        mine = self.embedder(job.model_id, inputs) if self.embedder is not None else None
        if mine is None:
            return self._vote(job, True, 0.6, "ok: well formed (not recomputed: no copy of the model here)")
        worst = min(emb_cosine(a, b) for a, b in zip(mine, vectors)) if len(mine) == len(vectors) else -1.0
        if worst < EMBED_MIN_COSINE:
            return self._vote(job, False, 0.0, f"recomputed vectors differ (cosine {worst:.4f})")
        return self._vote(job, True, 1.0, f"ok: recomputed (cosine {worst:.4f})")

    def _judge_text(self, job: InferenceJob, text: str, prompt: str) -> ValidatorVote:
        words = _tokenize(text)
        if not words:
            return self._vote(job, False, 0.0, "empty answer")
        visible = re.sub(r"\s", "", text)
        if len(visible) >= 3 and len(set(visible)) <= 2:
            return self._vote(job, False, 0.0, "character garbage")

        p_words = _tokenize(prompt)
        p_set = set(p_words)
        sim = cosine(_embed(prompt), _embed(text))
        score, reasons = 1.0, []

        if len(words) >= 30 and _repetition(words) > 0.5:
            score -= 0.6
            reasons.append("repetitive (looping) text")

        if p_words and len(words) >= 3 and len(words) <= 1.5 * len(p_words):
            new = sum(1 for w in words if w not in p_set)
            if new / len(words) < _ECHO_NEW_MAX and _coverage(p_words, words) >= _ECHO_COVERAGE_MIN:
                score -= 0.6
                reasons.append("echoes the prompt")

        if self._canned(text, prompt):
            score -= 1.0
            reasons.append("same answer as given to a different prompt")

        # Shared content words only: the 64-bucket hashed "embedding" collides
        # too often to tell an unrelated essay from an answer.
        if len(words) >= _OFF_TOPIC_MIN_WORDS and not (_content(words) & _content(p_words)):
            score -= 0.6
            reasons.append("off-topic: a long answer sharing no meaningful word with the prompt")

        accept = score >= 0.5
        return self._vote(job, accept, score, "; ".join(reasons) or "ok", sim)


def quorum_from_votes(
    job_id: str,
    miner_id: str,
    output_hash: str,
    votes: list[ValidatorVote],
    threshold: float = 0.67,
    payout_address: str = "",
    work_units: int = 0,
    job_kind: str = "text",
) -> Attestation:
    if not votes:
        return Attestation(
            job_id=job_id,
            miner_id=miner_id,
            output_hash=output_hash,
            votes=[],
            quorum_passed=False,
            accept_ratio=0.0,
            payout_address=payout_address,
            work_units=work_units,
            job_kind=job_kind,
        )
    accepts = sum(1 for v in votes if v.accept)
    ratio = accepts / len(votes)
    return Attestation(
        job_id=job_id,
        miner_id=miner_id,
        output_hash=output_hash,
        votes=votes,
        quorum_passed=ratio >= threshold,
        accept_ratio=ratio,
        payout_address=payout_address,
        work_units=work_units,
        job_kind=job_kind,
    )

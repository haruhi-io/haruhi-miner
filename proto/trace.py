"""Logit traces: what lets someone else check a miner really ran the model.

While generating, the miner records one leaf per output token: the top
TOP_K logits at that position and the token it emitted. It commits to the
whole trace (`trace_root`, in its signed receipt) before anyone asks.

**Sampling rule.** The token at position i is fixed by the logits and public
randomness from the job's seed:

    candidates = top TOP_K by logit, minus those below max + ln(MIN_P)
    token      = argmax over candidates of logit / temperature + G(seed, i, token)

with G Gumbel noise from sha256(seed | i | token) (the Gumbel-max trick: this
samples from the usual softmax distribution). Temperature 0 = plain argmax.
So given a leaf, anyone can confirm the emitted token is the one the miner's
own numbers dictate. That check is exact; no tolerance.

**Spot check.** The hash of the block sealed after the work was recorded
selects which jobs are checked (`selected`, SPOT_CHECK_PERCENT of them) and
at which positions (`challenge_positions`, several per job). The miner of a
selected job must post those leaves on chain, with Merkle proofs and its
token list, within the
deadline; the chain checks it opens the commitment and obeys the sampling
rule (`check_reveal`, no model needed), and slashes a miner that stays silent. A checker holding the same model replays the
prompt and the tokens before that position, gets its own logits, and
compares (`compare_logits`): the revealed numbers must match its own within
the tolerances (largest difference LOGIT_TOLERANCE, mean difference
LOGIT_MEAN_TOLERANCE, or the model's own in its registry entry), and no token the checker rates clearly above the
revealed cut-off may be missing from the candidates.

Where honest runs differ (measured, scripts/logit_drift.py): replaying the
miner's steps one token at a time gives bit-identical logits at any thread
count. What moves them is other jobs sharing the miner's batch (continuous
batching): up to about half a logit on a Q4 model. The tolerances sit above
that and below what a cheaper model produces.

What it buys: a miner that fakes a fraction f of its tokens is caught with
probability f per check. What it doesn't: the checker pays for a pass over
the prompt and the prefix, so only a sample of jobs is checked.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from array import array
from typing import Any, Sequence

TOP_K = 40
MIN_P = 0.05
# Constrained jobs (JSON mode, docs/BUILDERS.md "Phase 2"): before taking the
# top TOP_K, a token the job's grammar forbids has this subtracted from its
# logit. It is then always below the min-p cut (and below every allowed token
# at temperature 0), so the sampling rule can never pick it, and a leaf still
# lists TOP_K finite candidates. A checker applies the same grammar to the
# same prefix and compares like with like.
MASK_PENALTY = 10_000.0
_LN_MIN_P = math.log(MIN_P)
# Largest logit difference between two honest machines running the same GGUF
# that still counts as a match. Measured with scripts/logit_drift.py; see
# docs/spot-checks.md for the numbers behind the default.
LOGIT_TOLERANCE = float(os.getenv("LOGIT_TOLERANCE", "1.5"))
LOGIT_MEAN_TOLERANCE = float(os.getenv("LOGIT_MEAN_TOLERANCE", "0.4"))


def model_tolerances(entry: dict) -> tuple[float, float]:
    """(largest, mean) logit tolerance for a model's registry entry: its own
    `logit_tolerance` / `logit_mean_tolerance` where set (honest batched drift
    differs per model, docs/spot-checks.md), else the global ones."""
    def pick(key: str, default: float) -> float:
        try:
            v = float(entry.get(key, default))
        except (TypeError, ValueError):
            return default
        return v if v > 0 and v == v and v != float("inf") else default

    return pick("logit_tolerance", LOGIT_TOLERANCE), pick("logit_mean_tolerance", LOGIT_MEAN_TOLERANCE)


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def gumbel(seed: int, position: int, token: int) -> float:
    n = int.from_bytes(hashlib.sha256(f"{int(seed)}|{int(position)}|{int(token)}".encode()).digest()[:8], "big")
    u = (n + 0.5) / 2.0**64
    return -math.log(-math.log(u))


def pick_token(ids: Sequence[int], logits: Sequence[float], temperature: float, seed: int, position: int) -> int:
    """The token the sampling rule dictates for these candidates."""
    top = max(logits)
    best_id, best_score = -1, -math.inf
    for tok, logit in zip(ids, logits):
        if temperature <= 0:
            score = logit
        else:
            if logit < top + _LN_MIN_P:
                continue
            score = logit / temperature + gumbel(seed, position, tok)
        if score > best_score or (score == best_score and tok < best_id):
            best_id, best_score = int(tok), score
    return best_id


def leaf_hash(position: int, token: int, ids: Sequence[int], logits: Sequence[float]) -> str:
    body = [int(position), int(token), [int(i) for i in ids], [float(x) for x in logits]]
    return _h(json.dumps(body, separators=(",", ":")))


def merkle_root(hashes: Sequence[str]) -> str:
    if not hashes:
        return _h("empty")
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [_h(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


def merkle_proof(hashes: Sequence[str], index: int) -> list[str]:
    proof: list[str] = []
    level = list(hashes)
    i = index
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        proof.append(level[i ^ 1])
        level = [_h(level[j] + level[j + 1]) for j in range(0, len(level), 2)]
        i //= 2
    return proof


def merkle_verify(leaf: str, index: int, proof: Sequence[str], root: str) -> bool:
    node, i = leaf, index
    for sibling in proof:
        node = _h(sibling + node) if i & 1 else _h(node + sibling)
        i //= 2
    return node == root


def tokens_hash(tokens: Sequence[int]) -> str:
    return _h(json.dumps([int(t) for t in tokens], separators=(",", ":")))


def trace_root(tokens: Sequence[int], leaves_root: str) -> str:
    """Commitment to every emitted token and every leaf."""
    return _h(f"haruhi-trace-v1|{tokens_hash(tokens)}|{leaves_root}|{len(tokens)}")


def selected(block_hash: str, job_id: str, percent: int) -> bool:
    """Whether a job is spot-checked, from the hash of the block sealed after it."""
    n = int.from_bytes(hashlib.sha256(f"{block_hash}|{job_id}|select".encode()).digest(), "big")
    return n % 100 < int(percent)


def challenge_positions(block_hash: str, job_id: str, trace_len: int, count: int) -> list[int]:
    """Which positions of a job are checked (sorted, distinct), from a block
    sealed after it. A miner that fakes a fraction f of its tokens survives a
    check of n positions with probability (1 - f) ** n."""
    n = max(1, int(trace_len))
    want = min(max(1, int(count)), n)
    if want == n:
        return list(range(n))
    out: set[int] = set()
    i = 0
    while len(out) < want:
        out.add(int.from_bytes(hashlib.sha256(f"{block_hash}|{job_id}|{i}".encode()).digest(), "big") % n)
        i += 1
    return sorted(out)


MAX_TRACE_TOKENS = 8192


def valid_job_id(job_id: Any) -> bool:
    """A job id that can go in a URL path as it is: a miner looks its jobs up
    on the chain by id, and one it can't look up it can't reveal."""
    return (isinstance(job_id, str) and 0 < len(job_id) <= 128
            and all(c.isascii() and (c.isalnum() or c in "._-") for c in job_id)
            and job_id[0].isalnum())  # never "." or "..", which a URL path would swallow


def revealable(job_id: str, model_id: str, temperature: float, token_budget: int, sample_seed: int) -> str:
    """'' if a job with these parameters can be revealed on chain later
    (chain/committee.py normalize_reveal), else why not. A miner refuses
    traced jobs that fail this: it could be selected and unable to answer."""
    if not valid_job_id(job_id):
        return "job id must be 1 to 128 letters, digits, '.', '_' or '-', starting with a letter or digit"
    if not (isinstance(model_id, str) and 0 < len(model_id) <= 128):
        return "model id must be 1 to 128 characters"
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and 0 <= temperature <= 100):
        return "temperature must be between 0 and 100"
    if not 1 <= int(token_budget) <= MAX_TRACE_TOKENS:
        return f"a traced job may generate at most {MAX_TRACE_TOKENS} tokens"
    if not 0 <= int(sample_seed) < 2**62:
        return "sample seed out of range"
    return ""


class Trace:
    """A job's trace on the miner: tokens plus one (ids, logits) row per position."""

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self._ids: list[array] = []  # packed: a miner keeps many of these
        self._logits: list[array] = []

    def add(self, token: int, ids: Sequence[int], logits: Sequence[float]) -> None:
        """`logits` must be float32 values (what a model emits), so packing loses nothing."""
        self.tokens.append(int(token))
        self._ids.append(array("i", [int(i) for i in ids]))
        self._logits.append(array("f", [float(x) for x in logits]))

    @property
    def ids(self) -> list[list[int]]:
        return [a.tolist() for a in self._ids]

    @property
    def logits(self) -> list[list[float]]:
        return [a.tolist() for a in self._logits]

    def __len__(self) -> int:
        return len(self.tokens)

    def to_dict(self) -> dict[str, Any]:
        return {"tokens": list(self.tokens), "ids": self.ids, "logits": self.logits}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        t = cls()
        for tok, ids, logits in zip(d["tokens"], d["ids"], d["logits"]):
            t.add(tok, ids, logits)
        return t

    def leaf_hashes(self) -> list[str]:
        return [leaf_hash(i, t, self._ids[i].tolist(), self._logits[i].tolist())
                for i, t in enumerate(self.tokens)]

    def root(self) -> str:
        return trace_root(self.tokens, merkle_root(self.leaf_hashes())) if self.tokens else ""

    def reveal(self, positions: Sequence[int]) -> dict[str, Any]:
        """The token list and, for each position asked for, its leaf and proof."""
        hashes = self.leaf_hashes()
        return {
            "positions": [int(p) for p in positions],
            "tokens": list(self.tokens),
            "leaves": [{"position": int(p), "ids": self._ids[p].tolist(), "logits": self._logits[p].tolist(),
                        "proof": merkle_proof(hashes, p)} for p in positions],
            "leaves_root": merkle_root(hashes),
        }


def check_reveal(reveal: Any, root: str, trace_len: int, positions: Sequence[int], temperature: float,
                 seed: int) -> str:
    """'' if the reveal opens the committed trace at exactly `positions` and
    every emitted token there follows the sampling rule; else what is wrong.
    Needs no model."""
    try:
        tokens = [int(t) for t in reveal["tokens"]]
        want = [int(p) for p in positions]
        leaves = reveal["leaves"]
        if [int(p) for p in reveal["positions"]] != want or [int(x["position"]) for x in leaves] != want:
            return "the reveal is not for the positions asked for"
        if len(tokens) != trace_len or not all(0 <= p < len(tokens) for p in want):
            return "the token list is not the committed length"
        if trace_root(tokens, str(reveal["leaves_root"])) != root:
            return "the token list or leaves are not the ones committed"
        for leaf in leaves:
            p = int(leaf["position"])
            ids = [int(i) for i in leaf["ids"]]
            logits = [float(x) for x in leaf["logits"]]
            # Exactly TOP_K: with fewer, a miner could list only the token it
            # wanted and the sampling rule would mean nothing.
            if len(ids) != TOP_K or len(logits) != TOP_K or len(set(ids)) != TOP_K:
                return f"a leaf lists exactly {TOP_K} distinct candidates"
            if not all(math.isfinite(x) for x in logits):
                return "non-finite logits"
            if not merkle_verify(leaf_hash(p, tokens[p], ids, logits), p, [str(h) for h in leaf["proof"]],
                                 str(reveal["leaves_root"])):
                return f"the leaf at position {p} is not in the committed trace"
            if pick_token(ids, logits, temperature, seed, p) != tokens[p]:
                return f"the token at position {p} is not the one these logits and the seed dictate"
        return ""
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return f"malformed reveal: {exc}"


def compare_logits(ids: Sequence[int], logits: Sequence[float], mine: Sequence[float],
                   tolerance: float | None = None, mean_tolerance: float | None = None) -> str:
    """'' if revealed candidates agree with the checker's own full logits
    vector `mine` (indexed by token id); else what differs."""
    tol = LOGIT_TOLERANCE if tolerance is None else tolerance
    mean_tol = LOGIT_MEAN_TOLERANCE if mean_tolerance is None else mean_tolerance
    worst = total = 0.0
    for tok, logit in zip(ids, logits):
        if not 0 <= tok < len(mine):
            return f"token {tok} is not in the model's vocabulary"
        d = abs(float(mine[tok]) - logit)
        worst, total = max(worst, d), total + d
    if worst > tol:
        return f"logits differ by {worst:.3f} (tolerance {tol})"
    if total / len(ids) > mean_tol:
        return f"logits differ by {total / len(ids):.3f} on average (tolerance {mean_tol})"
    floor = min(logits)
    listed = set(ids)
    # A token the checker rates clearly above the revealed cut-off must be
    # listed (two honest runs can swap neighbours across it, each off by
    # well under the tolerance).
    for tok, value in enumerate(mine):
        if value > floor + tol and tok not in listed:
            return f"token {tok} (logit {float(value):.3f}) is missing from the candidates"
    return ""


def toy_logits(prompt: str, prefix: Sequence[int], vocab: int = 512) -> list[float]:
    """A stand-in "model" for the mock backend and tests: logits over a small
    vocabulary, a pure function of the prompt and the tokens so far."""
    out = []
    seed = hashlib.sha256((prompt + "|" + ",".join(map(str, prefix))).encode()).digest()
    block = b""
    for i in range(vocab):
        if i % 16 == 0:
            block = hashlib.sha256(seed + i.to_bytes(4, "big")).digest()
        out.append(block[(i % 16) * 2] / 16.0 + block[(i % 16) * 2 + 1] / 4096.0)  # exact in float32
    return out


def top_candidates(full: Sequence[float]) -> tuple[list[int], list[float]]:
    """The TOP_K (ids, logits) of a full logits vector: highest first, ties by id."""
    order = sorted(range(len(full)), key=lambda i: (-full[i], i))[:TOP_K]
    return order, [float(full[i]) for i in order]


def toy_trace(prompt: str, n_tokens: int, temperature: float, seed: int) -> Trace:
    trace = Trace()
    for i in range(max(1, int(n_tokens))):
        ids, logits = top_candidates(toy_logits(prompt, trace.tokens))
        trace.add(pick_token(ids, logits, temperature, seed, i), ids, logits)
    return trace

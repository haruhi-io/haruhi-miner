"""Continuous batching on one llama.cpp model.

Before: one request at a time, others wait in line. On a CPU, generating a
token is limited by reading the weights from RAM, so serving one request
uses a fraction of what the machine can do.

Now: one context holds up to `n_parallel` sequences, each with its own slice
of the KV cache. A single engine thread loops:

    1. take new requests into free slots
    2. build one batch: the next token of every running request, then as much
       of the waiting prompts as still fits in `n_batch`
    3. one llama_decode for the whole batch (the weights are read once)
    4. sample each sequence that produced logits, finish the ones that hit
       end-of-text, a stop string or max_tokens, free their slot

So 4 requests at once cost little more than 1 per step, and a long prompt
from a new user doesn't stall everyone already generating (it is fed in
chunks alongside them).

Thread safety: only the engine thread touches the llama.cpp context.
Callers block on `submit()` from any thread.

Traced jobs (`generate(..., job_seed=...)`) are sampled by the public rule in
proto/trace.py and record the top logits at every position, so the work can
be spot-checked. `logits_after(tokens)` returns the model's logits after a
token sequence: what a checker compares a miner's revealed numbers with.
"""

from __future__ import annotations

import ctypes
import queue
import random
import threading
from dataclasses import dataclass, field
from typing import Callable

import llama_cpp as L
import numpy as np

from proto.trace import MASK_PENALTY, TOP_K, Trace, pick_token


class EngineClosed(RuntimeError):
    pass


class GrammarError(ValueError):
    """A token sequence the grammar doesn't allow (or a grammar that won't parse)."""


_TOKEN_DATA = np.dtype([("id", np.int32), ("logit", np.float32), ("p", np.float32)])


class GrammarMask:
    """Which tokens a GBNF grammar allows next, as it follows a sequence
    (docs/BUILDERS.md "Phase 2"). Uses only the vocabulary, so a checker can
    run one on any thread."""

    def __init__(self, vocab, n_vocab: int, grammar: str) -> None:
        self.smpl = L.llama_sampler_init_grammar(vocab, grammar.encode("utf-8"), b"root")
        if not self.smpl:
            raise GrammarError("the grammar doesn't parse")
        self.n = int(n_vocab)
        self._data = (L.llama_token_data * self.n)()
        self._np = np.frombuffer(self._data, dtype=_TOKEN_DATA)
        self._ids = np.arange(self.n, dtype=np.int32)
        self._arr = L.llama_token_data_array(data=self._data, size=self.n, selected=-1, sorted=False)

    def _apply(self, ids: np.ndarray) -> np.ndarray:
        k = len(ids)
        self._np["id"][:k] = ids
        self._np["logit"][:k] = 0.0
        self._np["p"][:k] = 0.0
        self._arr.size, self._arr.selected, self._arr.sorted = k, -1, False
        L.llama_sampler_apply(self.smpl, ctypes.byref(self._arr))
        return np.isfinite(self._np["logit"][:k])

    def allowed(self) -> np.ndarray:
        """A boolean per token id: may it come next?"""
        ok = self._apply(self._ids)
        out = np.zeros(self.n, dtype=bool)
        out[self._np["id"][: self.n]] = ok
        return out

    def allows(self, token: int) -> bool:
        return bool(self._apply(np.array([int(token)], dtype=np.int32))[0])

    def accept(self, token: int) -> None:
        """Follow `token`. GrammarError if it isn't allowed (llama.cpp would abort)."""
        if not self.allows(token):
            raise GrammarError(f"token {token} breaks the grammar")
        L.llama_sampler_accept(self.smpl, int(token))

    def close(self) -> None:
        if self.smpl:
            L.llama_sampler_free(self.smpl)
            self.smpl = None


def penalize(logits: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """`logits` (float32) with MASK_PENALTY taken off every forbidden token."""
    out = np.array(logits, dtype=np.float32, copy=True)
    out[~allowed] -= np.float32(MASK_PENALTY)
    return out


@dataclass
class _Req:
    tokens: list[int]
    max_tokens: int
    temperature: float
    stop: list[str]
    seed: int
    done: threading.Event = field(default_factory=threading.Event)
    out: list[int] = field(default_factory=list)
    text: str = ""
    error: str | None = None
    # engine-side state
    seq: int = -1
    fed: int = 0  # prompt tokens already decoded
    sampler: object = None
    logit_idx: int = -1  # this step's output index in the batch, or -1
    job_seed: int | None = None  # set: sample by the traced rule (proto/trace.py)
    trace: Trace | None = None
    probe: bool = False  # just return the logits after `tokens` (+ `forced`)
    forced: list[int] = field(default_factory=list)  # probe: tokens fed one per step, as when generated
    capture_at: set = field(default_factory=set)  # probe: also keep the logits at these positions
    captured: dict = field(default_factory=dict)
    logits: object = None
    on_text: Callable[[str], None] | None = None  # called with the text so far after each token
    grammar: str = ""  # GBNF the answer must follow (JSON mode), "" for none
    mask: GrammarMask | None = None  # traced + grammar: engine-side state


class BatchEngine:
    def __init__(
        self,
        llm,  # llama_cpp.Llama: provides the model, tokenizer and chat template
        n_parallel: int = 4,
        n_ctx_per_seq: int = 2048,
        n_batch: int = 512,
        n_threads: int | None = None,
        n_threads_batch: int | None = None,
    ) -> None:
        self.llm = llm
        self.n_parallel = n_parallel
        self.n_ctx_per_seq = n_ctx_per_seq
        self.n_batch = n_batch
        p = L.llama_context_default_params()
        p.n_ctx = n_ctx_per_seq * n_parallel
        p.n_batch = n_batch
        p.n_ubatch = min(n_batch, 512)
        p.n_seq_max = n_parallel
        p.kv_unified = False  # each sequence gets its own n_ctx_per_seq
        # Generation is limited by memory speed, reading the prompt by compute,
        # so the two can use different thread counts (n_threads_batch: prompt).
        if n_threads:
            p.n_threads = p.n_threads_batch = n_threads
        if n_threads_batch:
            p.n_threads_batch = n_threads_batch
        self.ctx = L.llama_init_from_model(llm.model, p)
        if not self.ctx:
            raise RuntimeError("could not create batched llama.cpp context")
        self.mem = L.llama_get_memory(self.ctx)
        self.vocab = L.llama_model_get_vocab(llm.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        self.batch = L.llama_batch_init(n_batch, 0, 1)
        self._inbox: queue.Queue[_Req | None] = queue.Queue()
        self._free = list(range(n_parallel))
        self._active: list[_Req] = []
        self._closed = False
        self.steps = 0
        self._thread = threading.Thread(target=self._loop, name="batch-engine", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public

    def submit(
        self,
        tokens: list[int],
        max_tokens: int,
        temperature: float = 0.7,
        stop: list[str] | None = None,
        seed: int | None = None,
        timeout: float | None = None,
    ) -> tuple[str, int]:
        req = self.generate(tokens, max_tokens, temperature, stop, seed=seed, timeout=timeout)
        return req.text, len(req.out)

    def generate(
        self,
        tokens: list[int],
        max_tokens: int,
        temperature: float = 0.7,
        stop: list[str] | None = None,
        seed: int | None = None,
        job_seed: int | None = None,
        timeout: float | None = None,
        on_text: Callable[[str], None] | None = None,
        grammar: str = "",
    ) -> _Req:
        """Like submit(), returning the finished request: `.text`, `.out`
        (token ids) and, with `job_seed`, `.trace`. `on_text(text_so_far)` is
        called from the engine thread after each token: keep it quick.
        `grammar`: GBNF the answer must follow; with `job_seed` it is applied
        by MASK_PENALTY (proto/trace.py), so the trace can still be checked."""
        req = _Req(
            tokens=list(tokens),
            max_tokens=max(1, int(max_tokens)),
            temperature=float(temperature),
            stop=[s for s in (stop or []) if s],
            seed=random.getrandbits(32) if seed is None else seed,
            job_seed=job_seed,
            trace=Trace() if job_seed is not None else None,
            on_text=on_text,
            grammar=grammar,
        )
        return self._run(req, timeout)

    def grammar_masks(self, grammar: str, generated: list[int], positions: list[int]) -> dict[int, np.ndarray]:
        """What `grammar` allowed at each of `positions` of `generated`: what a
        checker needs to penalise its own logits the way the miner had to.
        GrammarError if a token before the last position breaks the grammar."""
        g = GrammarMask(self.vocab, self.n_vocab, grammar)
        try:
            want, out = set(int(p) for p in positions), {}
            for i in range(max(want) + 1):
                if i in want:
                    out[i] = g.allowed()
                if i < max(want):
                    g.accept(generated[i])
            return out
        finally:
            g.close()

    def logits_after(self, tokens: list[int], generated: list[int] | None = None,
                     timeout: float | None = None) -> np.ndarray:
        """The model's logits for the token that would follow `tokens` +
        `generated`. `tokens` (the prompt) is decoded as a batch and
        `generated` one token per step, the way a miner produced them: on
        quantized models the two ways give visibly different floats, so a
        checker must replay the miner's steps to compare like with like."""
        req = _Req(tokens=list(tokens), max_tokens=1, temperature=0.0, stop=[], seed=0, probe=True,
                   forced=list(generated or []))
        if len(req.tokens) + len(req.forced) + 1 > self.n_ctx_per_seq:
            raise ValueError("sequence is longer than this miner's context")
        return self._run(req, timeout).logits

    def logits_at(self, tokens: list[int], generated: list[int], positions: list[int],
                  timeout: float | None = None) -> dict[int, np.ndarray]:
        """The logits a miner had when it chose `generated[p]`, for each p in
        `positions`, in one replay of the job up to the last of them."""
        last = max(positions)
        req = _Req(tokens=list(tokens), max_tokens=1, temperature=0.0, stop=[], seed=0, probe=True,
                   forced=list(generated[:last]), capture_at=set(int(p) for p in positions))
        if len(req.tokens) + len(req.forced) + 1 > self.n_ctx_per_seq:
            raise ValueError("sequence is longer than this miner's context")
        return self._run(req, timeout).captured

    def _run(self, req: _Req, timeout: float | None) -> _Req:
        if self._closed:
            raise EngineClosed("engine closed")
        if not req.tokens:
            raise ValueError("empty prompt")
        if len(req.tokens) + 1 > self.n_ctx_per_seq:
            raise ValueError(f"prompt is {len(req.tokens)} tokens; this miner's context is {self.n_ctx_per_seq}")
        self._inbox.put(req)
        if not req.done.wait(timeout):
            raise TimeoutError("generation timed out")
        if req.error:
            raise RuntimeError(req.error)
        return req

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._inbox.put(None)
        self._thread.join(timeout=30)
        L.llama_batch_free(self.batch)
        L.llama_free(self.ctx)

    # ------------------------------------------------------------ engine

    def _make_sampler(self, req: _Req):
        chain = L.llama_sampler_chain_init(L.llama_sampler_chain_default_params())
        if req.grammar:
            g = L.llama_sampler_init_grammar(self.vocab, req.grammar.encode("utf-8"), b"root")
            if not g:
                raise GrammarError("the grammar doesn't parse")
            L.llama_sampler_chain_add(chain, g)  # the chain owns it now
        if req.temperature <= 0:
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_greedy())
        else:
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_top_k(40))
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_top_p(0.95, 1))
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_min_p(0.05, 1))
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_temp(req.temperature))
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_dist(req.seed))
        return chain

    def _admit(self, block: bool) -> bool:
        """Move waiting requests into free slots. Returns False on shutdown."""
        while self._free:
            try:
                req = self._inbox.get(block=block and not self._active)
            except queue.Empty:
                return True
            if req is None:
                return False
            try:
                req.sampler = None if (req.probe or req.job_seed is not None) else self._make_sampler(req)
                if req.grammar and req.job_seed is not None:
                    req.mask = GrammarMask(self.vocab, self.n_vocab, req.grammar)
            except GrammarError as exc:
                req.error = str(exc)
                req.done.set()
                continue
            req.seq = self._free.pop(0)
            L.llama_memory_seq_rm(self.mem, req.seq, -1, -1)
            self._active.append(req)
            block = False
        return True

    def _logits(self, idx: int) -> np.ndarray:
        """This step's logits for batch output `idx` (a view; copy to keep)."""
        return np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, idx), shape=(self.n_vocab,))

    @staticmethod
    def _top(arr: np.ndarray) -> tuple[list[int], list[float]]:
        """The TOP_K candidates: highest logit first, ties by token id."""
        k = min(TOP_K, arr.shape[0])
        part = np.argpartition(arr, -k)[-k:]
        order = part[np.lexsort((part, -arr[part]))]
        return order.tolist(), arr[order].astype(float).tolist()

    def _add(self, n: int, token: int, pos: int, seq: int, logits: bool) -> None:
        b = self.batch
        b.token[n] = token
        b.pos[n] = pos
        b.n_seq_id[n] = 1
        b.seq_id[n][0] = seq
        b.logits[n] = 1 if logits else 0

    def _finish(self, req: _Req, error: str | None = None) -> None:
        req.error = error
        if req.sampler is not None:
            L.llama_sampler_free(req.sampler)
            req.sampler = None
        if req.mask is not None:
            req.mask.close()
            req.mask = None
        L.llama_memory_seq_rm(self.mem, req.seq, -1, -1)
        self._free.append(req.seq)
        self._active.remove(req)
        req.done.set()

    def _loop(self) -> None:
        running = True
        while running or self._active:
            if running:
                running = self._admit(block=True)
            if not self._active:
                continue
            # 1. one token for every request that is generating
            n = 0
            for r in self._active:
                r.logit_idx = -1
                if r.fed == len(r.tokens) and r.out:
                    self._add(n, r.out[-1], len(r.tokens) + len(r.out) - 1, r.seq, True)
                    r.logit_idx = n
                    n += 1
            # 2. fill the rest with prompt chunks
            for r in self._active:
                if r.fed >= len(r.tokens) or n >= self.n_batch:
                    continue
                take = min(len(r.tokens) - r.fed, self.n_batch - n)
                for i in range(take):
                    pos = r.fed + i
                    last = pos == len(r.tokens) - 1
                    self._add(n, r.tokens[pos], pos, r.seq, last)
                    if last:
                        r.logit_idx = n
                    n += 1
                r.fed += take
            self.batch.n_tokens = n
            rc = L.llama_decode(self.ctx, self.batch)
            self.steps += 1
            if rc != 0:
                for r in list(self._active):
                    self._finish(r, f"llama_decode failed ({rc})")
                continue
            # 3. sample and check for the end
            for r in list(self._active):
                if r.logit_idx < 0:
                    continue
                if r.probe:
                    if len(r.out) in r.capture_at:
                        r.captured[len(r.out)] = self._logits(r.logit_idx).copy()
                    if len(r.out) < len(r.forced):
                        r.out.append(r.forced[len(r.out)])
                    else:
                        r.logits = self._logits(r.logit_idx).copy()
                        self._finish(r)
                    continue
                if r.job_seed is not None:
                    arr = self._logits(r.logit_idx)
                    if r.mask is not None:
                        arr = penalize(arr, r.mask.allowed())
                    ids, logits = self._top(arr)
                    tok = pick_token(ids, logits, r.temperature, r.job_seed, len(r.out))
                    if r.mask is not None:
                        try:
                            r.mask.accept(tok)
                        except GrammarError:
                            self._finish(r, "no token the grammar allows is left")
                            continue
                    if not L.llama_vocab_is_eog(self.vocab, tok):
                        r.trace.add(tok, ids, logits)
                else:
                    tok = L.llama_sampler_sample(r.sampler, self.ctx, r.logit_idx)
                if L.llama_vocab_is_eog(self.vocab, tok):
                    self._finish(r)
                    continue
                r.out.append(tok)
                r.text = self.llm.detokenize(r.out).decode("utf-8", errors="ignore")
                hit = next((s for s in r.stop if s in r.text), None)
                if hit is not None:
                    r.text = r.text[: r.text.index(hit)]
                    self._finish(r)
                elif len(r.out) >= r.max_tokens or len(r.tokens) + len(r.out) >= self.n_ctx_per_seq:
                    self._finish(r)
                elif r.on_text is not None:
                    try:
                        r.on_text(r.text)
                    except Exception:  # noqa: BLE001 - a listener never stops generation
                        r.on_text = None
        # drain anything left in the inbox
        while True:
            try:
                req = self._inbox.get_nowait()
            except queue.Empty:
                break
            if req is not None:
                req.error = "engine closed"
                req.done.set()

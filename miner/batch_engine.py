"""Continuous batching on one llama.cpp model (ROADMAP 1.6h).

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
"""

from __future__ import annotations

import ctypes
import queue
import random
import threading
from dataclasses import dataclass, field

import llama_cpp as L


class EngineClosed(RuntimeError):
    pass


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


class BatchEngine:
    def __init__(
        self,
        llm,  # llama_cpp.Llama: provides the model, tokenizer and chat template
        n_parallel: int = 4,
        n_ctx_per_seq: int = 2048,
        n_batch: int = 512,
        n_threads: int | None = None,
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
        if n_threads:
            p.n_threads = p.n_threads_batch = n_threads
        self.ctx = L.llama_init_from_model(llm.model, p)
        if not self.ctx:
            raise RuntimeError("could not create batched llama.cpp context")
        self.mem = L.llama_get_memory(self.ctx)
        self.vocab = L.llama_model_get_vocab(llm.model)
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
        if self._closed:
            raise EngineClosed("engine closed")
        if not tokens:
            raise ValueError("empty prompt")
        if len(tokens) + 1 > self.n_ctx_per_seq:
            raise ValueError(f"prompt is {len(tokens)} tokens; this miner's context is {self.n_ctx_per_seq}")
        req = _Req(
            tokens=list(tokens),
            max_tokens=max(1, int(max_tokens)),
            temperature=float(temperature),
            stop=[s for s in (stop or []) if s],
            seed=random.getrandbits(32) if seed is None else seed,
        )
        self._inbox.put(req)
        if not req.done.wait(timeout):
            raise TimeoutError("generation timed out")
        if req.error:
            raise RuntimeError(req.error)
        return req.text, len(req.out)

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
            req.seq = self._free.pop(0)
            req.sampler = self._make_sampler(req)
            L.llama_memory_seq_rm(self.mem, req.seq, -1, -1)
            self._active.append(req)
            block = False
        return True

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
        # drain anything left in the inbox
        while True:
            try:
                req = self._inbox.get_nowait()
            except queue.Empty:
                break
            if req is not None:
                req.error = "engine closed"
                req.done.set()

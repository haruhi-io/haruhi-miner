"""CPU miner worker: real GGUF via llama.cpp, deterministic mock otherwise."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from collections import OrderedDict

from proto.chat import (
    DEFAULT_SYSTEM_PROMPT, JSON_GBNF, ChatError, ChatPrompt, encode_embeddings, encode_tool_output,
    parse_chat, parse_embed, parse_tool_calls, template_messages, template_tools, uses_grammar,
)
from proto.schemas import InferenceJob, JobResult, job_accepted


class ModelNotServedError(ValueError):
    """Raised when a job names a model this miner does not run."""


class MinerBusyError(RuntimeError):
    """The queue for the loaded model is full; the caller should retry elsewhere."""


SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT

# Reasoning models (Qwen3) think out loud by default, so users would pay for
# hidden reasoning tokens. For models flagged `disable_thinking` in the
# registry, the prompt gets the empty think block that Qwen3's own template
# adds when enable_thinking=false, and any think block left in the output is
# removed.
EMPTY_THINK = "<think>\n\n</think>\n\n"
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)
_REGISTRY = Path(__file__).resolve().parents[1] / "config" / "model_registry.json"


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def stream_prefix(raw: str, stop: list[str], disable_thinking: bool) -> str:
    """The part of a generation still in progress that the final answer is
    sure to start with, for streaming (docs/latency.md). It holds back what a
    stop string still being written could cut off, any think block, and
    trailing whitespace, which the final answer strips."""
    hold = max((len(x) for x in stop), default=1) - 1
    text = raw[: len(raw) - hold] if hold > 0 else raw
    if disable_thinking:
        if "<think>" in raw and "</think>" not in text:
            return ""  # still thinking, or the close tag isn't safely past the cut
        text = _THINK_RE.sub("", text)
        tail = text[-len("<think>"):]
        for i in range(len(tail), 0, -1):  # "<thi" at the end may grow into a think block
            if "<think>".startswith(tail[-i:]):
                text = text[:-i]
                break
    return text.strip()


class _Partial:
    """Passes on a growing prefix of the answer, only when it grew."""

    def __init__(self, sink) -> None:
        self.sink, self.sent = sink, ""

    def __call__(self, text: str) -> None:
        if len(text) > len(self.sent) and text.startswith(self.sent):
            self.sent = text
            self.sink(text)


# gpt-oss speaks the "harmony" format: an analysis channel (its reasoning),
# then the answer on the final channel. Only the final channel is the answer.
# The final channel's header. The model may add a format to it, as in
# "<|channel|>final <|constrain|>json<|message|>", for structured answers.
_HARMONY_FINAL = re.compile(r"<\|channel\|>final(?:\s*<\|constrain\|>[^<]*)?<\|message\|>")
_HARMONY_ENDS = ("<|return|>", "<|end|>", "<|start|>", "<|call|>")


def harmony_final(text: str) -> str:
    """The final-channel answer from harmony output; "" if the model never got
    to one (it spent its whole budget reasoning)."""
    last = None
    for last in _HARMONY_FINAL.finditer(text):
        pass
    if last is None:
        return "" if "<|channel|>" in text else text.strip()
    out = text[last.end():]
    for end in _HARMONY_ENDS:
        out = out.split(end, 1)[0]
    return out.strip()


def registry_flags(model_id: str) -> dict[str, Any]:
    """The registry entry for model_id ({} if unknown or unreadable)."""
    path = Path(os.getenv("MODEL_REGISTRY") or _REGISTRY)
    try:
        for m in json.loads(path.read_text("utf-8"))["models"]:
            if m.get("model_id") == model_id:
                return m
    except (OSError, ValueError, KeyError):
        pass
    return {}


def chat_messages(prompt: str) -> list[dict[str, Any]]:
    """The messages a chat job's prompt holds (proto/chat.py), as the model's
    chat template gets them: the network's system prompt first when there is
    none, the JSON-mode instruction added to it."""
    return template_messages(parse_chat(prompt))


class MinerWorker:
    def __init__(
        self,
        miner_id: str | None = None,
        model_path: str | None = None,
        model_id: str | None = None,
        require_gguf: bool | None = None,
        payout_address: str | None = None,
        identity: Any = None,
    ) -> None:
        # Node key that signs each result (proto/signing.py). MINER_NODE_KEY
        # names a key file for miners started without one (push / in-process).
        if identity is None and os.getenv("MINER_NODE_KEY"):
            from shard.transport import NodeIdentity

            identity = NodeIdentity.load_or_create(os.environ["MINER_NODE_KEY"])
        self.identity = identity
        if identity is not None:
            miner_id = f"m-{identity.node_id[:16]}"
        self.miner_id = miner_id or os.getenv("MINER_ID", "miner-1")
        self._payout_address = payout_address
        self.model_path = model_path if model_path is not None else os.getenv("MODEL_PATH")
        self.model_id = model_id or os.getenv("MODEL_ID") or self._default_model_id()
        self.require_gguf = (
            require_gguf
            if require_gguf is not None
            else os.getenv("REQUIRE_GGUF", "0") in ("1", "true", "True")
        )
        self.n_ctx = int(os.getenv("N_CTX") or 2048)
        self.n_threads = int(os.getenv("N_THREADS") or os.cpu_count() or 4)
        # Threads for reading the prompt. Generation is limited by memory speed
        # (extra threads don't help), prompt reading by compute (they do).
        self.n_threads_batch = int(os.getenv("N_THREADS_BATCH") or self.n_threads)
        self.n_gpu_layers = int(os.getenv("N_GPU_LAYERS") or 0)  # CPU default
        self._llm: Any = None
        self._load_error: str | None = None
        self.backend = "mock"
        # Logit traces of recent jobs (proto/trace.py), kept until the chain
        # has had its chance to select them for a spot check. About 120 KB
        # per 256-token job. Each: {"trace", "params", "at", "settled"}.
        self._traces: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._running: set[str] = set()  # traced job ids being generated right now
        self._trace_keep = int(os.getenv("TRACE_KEEP") or 1000)
        self._trace_lock = threading.Lock()
        # Saved here too, so a restart inside a reveal window loses nothing.
        self._trace_dir = Path(os.environ["TRACE_DIR"]) if os.getenv("TRACE_DIR") else None
        self._load_traces()
        # (payout public key, signature): the payout address authorising this
        # node key. MINER_AUTH="pubkey:signature" for a key kept elsewhere
        # (`python -m wallet authorize-miner`).
        auth = os.getenv("MINER_AUTH", "")
        self.payout_auth: tuple[str, str] | None = tuple(auth.split(":", 1)) if ":" in auth else None
        # llama.cpp model objects are not thread-safe: concurrent calls crash
        # the process. One job runs at a time; up to MAX_QUEUE more may wait.
        self._llm_lock = threading.Lock()
        self._count_lock = threading.Lock()
        self.in_flight = 0  # running + waiting
        self.max_queue = int(os.getenv("MAX_QUEUE") or 4)
        # Continuous batching: generate this many jobs at once
        # in one llama.cpp context. 1 = the old one-at-a-time path.
        self.n_parallel = max(1, int(os.getenv("N_PARALLEL") or 4))
        self._engine: Any = None
        self._chat_formatter: Any = None
        flags = registry_flags(self.model_id)
        # "embed": an embedding model, which takes only embedding jobs (docs/BUILDERS.md).
        self.job_kind = str(flags.get("job_kind") or "text")
        # How the model writes tool calls ("hermes", "harmony"); "" = it can't.
        self.tool_format = str(flags.get("tool_format") or "")
        self.disable_thinking = bool(flags.get("disable_thinking"))
        # Harmony models (gpt-oss): reasoning effort written into the prompt, and
        # extra tokens for the hidden analysis so it doesn't eat the answer's budget.
        self.harmony = bool(flags.get("harmony"))
        self.reasoning_effort = str(flags.get("reasoning_effort") or "")
        self.reasoning_budget = int(flags.get("reasoning_budget") or 0)

        if self.model_path:
            self._load_llama(self.model_path)
        elif self.require_gguf:
            raise RuntimeError("REQUIRE_GGUF=1 but MODEL_PATH is not set")

    def _default_model_id(self) -> str:
        if self.model_path:
            return Path(self.model_path).stem
        return "pouw-mock"

    def _load_llama(self, path: str) -> None:
        p = Path(path)
        if not p.is_file():
            msg = f"MODEL_PATH not found: {path}"
            self._load_error = msg
            if self.require_gguf:
                raise FileNotFoundError(msg)
            print(f"[miner] {msg}; using mock inference")
            return
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:
            msg = (
                "llama-cpp-python is not installed. "
                "Run: pip install -r requirements-gguf.txt"
            )
            self._load_error = msg
            if self.require_gguf:
                raise RuntimeError(msg) from exc
            print(f"[miner] {msg}; using mock inference")
            return

        try:
            print(
                f"[miner] loading GGUF {p} "
                f"(n_ctx={self.n_ctx}, n_threads={self.n_threads}/{self.n_threads_batch}, "
                f"n_gpu_layers={self.n_gpu_layers})"
            )
            if self.job_kind == "embed":
                self._llm = Llama(model_path=str(p), embedding=True, n_ctx=self.n_ctx, n_threads=self.n_threads,
                                  n_threads_batch=self.n_threads_batch, n_gpu_layers=self.n_gpu_layers,
                                  verbose=os.getenv("LLAMA_VERBOSE", "0") in ("1", "true", "True"))
                self.backend = "llama"
                print(f"[miner] embedding model ready as model_id={self.model_id}")
                return
            batched = self.n_parallel > 1
            self._llm = Llama(
                model_path=str(p),
                # With batching, this context only serves tokenize/detokenize;
                # the engine opens its own n_parallel x n_ctx context.
                n_ctx=256 if batched else self.n_ctx,
                n_threads=self.n_threads,
                n_threads_batch=self.n_threads_batch,
                n_gpu_layers=self.n_gpu_layers,
                verbose=os.getenv("LLAMA_VERBOSE", "0") in ("1", "true", "True"),
            )
            self.backend = "llama"
            if batched:
                from miner.batch_engine import BatchEngine

                self._engine = BatchEngine(
                    self._llm,
                    n_parallel=self.n_parallel,
                    n_ctx_per_seq=self.n_ctx,
                    n_threads=self.n_threads,
                    n_threads_batch=self.n_threads_batch,
                )
                self._chat_formatter = self._make_chat_formatter()
                print(f"[miner] continuous batching: {self.n_parallel} jobs at once")
            print(f"[miner] GGUF ready as model_id={self.model_id}")
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            self._llm = None
            if self.require_gguf:
                raise RuntimeError(f"failed to load GGUF: {exc}") from exc
            print(f"[miner] GGUF load failed ({exc}); using mock inference")

    def status(self) -> dict[str, Any]:
        return {
            "miner_id": self.miner_id,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "backend": self.backend,
            "require_gguf": self.require_gguf,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "n_threads_batch": self.n_threads_batch,
            "n_gpu_layers": self.n_gpu_layers,
            "load_error": self._load_error,
            "gguf_loaded": self._llm is not None,
            "in_flight": self.in_flight,
            "max_queue": self.max_queue,
            "parallel": self.parallel,
        }

    @property
    def parallel(self) -> int:
        """Jobs this miner generates at the same time."""
        return self._engine.n_parallel if self._engine is not None else 1

    @property
    def payout_address(self) -> str:
        """This miner's own Haruhi address (MINER_ADDRESS on the miner's machine)."""
        addr = self._payout_address if self._payout_address is not None else os.getenv("MINER_ADDRESS", "")
        if addr:
            from haruhi_wallet.address import is_valid_address

            if not is_valid_address(addr):
                # The chain credits rewards to the string as given, so refuse before any work is done.
                raise ValueError(f"invalid MINER_ADDRESS: {addr!r} is not a valid haruhi address")
        return addr

    def served_model_ids(self) -> list[str]:
        from miner.capacity import served_model_ids

        return served_model_ids(self.model_id, self.model_path, self.backend)

    def _run_llama_serialized(self, job: InferenceJob, on_partial=None) -> tuple[str, int, Any]:
        with self._count_lock:
            # `parallel` running + max_queue waiting
            if self.in_flight >= self.parallel + self.max_queue:
                raise MinerBusyError(f"miner busy: {self.in_flight} jobs in flight")
            self.in_flight += 1
        try:
            if self._engine is not None:
                return self._run_llama_traced(job, on_partial)
            with self._llm_lock:
                return (*self._run_llama(job), None)  # the one-at-a-time path keeps no trace
        finally:
            with self._count_lock:
                self.in_flight -= 1

    def _make_chat_formatter(self):
        """The GGUF's own chat template, built the way llama-cpp-python does."""
        llm = self._llm
        template = (getattr(llm, "metadata", None) or {}).get("tokenizer.chat_template")
        if not template:
            return None
        from llama_cpp import llama_chat_format

        eos, bos = llm.token_eos(), llm.token_bos()
        return llama_chat_format.Jinja2ChatFormatter(
            template=template,
            eos_token=llm._model.token_get_text(eos) if eos != -1 else "",
            bos_token=llm._model.token_get_text(bos) if bos != -1 else "",
            stop_token_ids=[eos],
        )

    def _run_llama_batched(self, job: InferenceJob) -> tuple[str, int]:
        """Same prompts as `_run_llama`, generated through the batch engine."""
        return self._run_llama_traced(job)[:2]

    def _run_llama_traced(self, job: InferenceJob, on_partial=None) -> tuple[str, int, Any]:
        """(answer, tokens, trace). With a sample seed the job is sampled by
        the public rule and its logits are recorded (proto/trace.py).
        `on_partial(text_so_far)` streams the answer as it grows; gpt-oss
        (harmony) answers aren't streamed yet: the answer is cut to the job's
        tokens only at the end."""
        tokens, stop = self._prompt_tokens(job)
        cp = self._chat(job)
        budget = job.max_tokens + (self.reasoning_budget if self.harmony else 0)
        grammar = JSON_GBNF if uses_grammar(cp, self.harmony) else ""
        on_text = None
        # A tool job's answer is a JSON document made at the end: nothing to stream.
        if on_partial is not None and not self.harmony and not cp.uses_tools:
            emit = _Partial(on_partial)
            think = self.disable_thinking
            on_text = lambda raw: emit(stream_prefix(raw, stop, think))  # noqa: E731
        trace = None
        if job.sample_seed >= 0:
            req = self._engine.generate(tokens, budget, temperature=job.temperature, stop=stop,
                                        job_seed=job.sample_seed, on_text=on_text, grammar=grammar)
            raw, n_out, trace = req.text, len(req.out), req.trace
        elif on_text is not None or grammar:
            req = self._engine.generate(tokens, budget, temperature=job.temperature, stop=stop,
                                        on_text=on_text, grammar=grammar)
            raw, n_out = req.text, len(req.out)
        else:
            raw, n_out = self._engine.submit(tokens, budget, temperature=job.temperature, stop=stop)
        text, n = self._final_answer(raw, n_out, job)
        return text, n, trace

    @staticmethod
    def _chat(job: InferenceJob) -> ChatPrompt:
        try:
            return parse_chat(job.prompt)
        except ChatError as exc:
            raise ValueError(f"refusing the job: {exc}") from exc

    def _final_answer(self, raw: str, n_out: int, job: InferenceJob) -> tuple[str, int]:
        """(answer, tokens counted) from the engine's raw text. A tool job's
        answer is the tool-format document (proto/chat.py encode_tool_output)."""
        cp = self._chat(job)
        if cp.uses_tools and self.tool_format:
            content, calls = parse_tool_calls(raw, self.tool_format, cp, job.prompt)
            if self.harmony:
                if calls:
                    # The hidden analysis is the miner's cost: only the calls are counted.
                    n = len(self._llm.tokenize(encode_tool_output("", calls).encode("utf-8"), add_bos=False,
                                               special=False)) if self._llm is not None else 1
                    return encode_tool_output("", calls), max(1, min(n, job.max_tokens))
                text, n = self._harmony_answer(raw, job.max_tokens)
                return encode_tool_output(text, []), n
            if self.disable_thinking:
                content = strip_thinking(content)
            return encode_tool_output(content, calls), max(1, n_out)
        if self.harmony:
            text, n = self._harmony_answer(raw, job.max_tokens)
        else:
            text, n = self._clean(raw), max(1, n_out)
        if cp.uses_tools:
            return encode_tool_output(text, []), n  # a model that can't call tools still answers in the format
        return text, n

    def _prompt_tokens(self, job: InferenceJob) -> tuple[list[int], list[str]]:
        """(prompt token ids, stop strings) exactly as this model is prompted."""
        llm = self._llm
        if self._chat_formatter is not None:
            cp = self._chat(job)
            tools = template_tools(cp) if self.tool_format else None
            res = self._chat_formatter(messages=template_messages(cp), **({"tools": tools} if tools else {}))
            stop = res.stop if isinstance(res.stop, list) else ([res.stop] if res.stop else [])
            prompt = res.prompt + (EMPTY_THINK if self.disable_thinking else "")
            if self.reasoning_effort:
                # The gpt-oss template writes its default effort into the system message.
                prompt = prompt.replace("Reasoning: medium", f"Reasoning: {self.reasoning_effort}", 1)
            tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=not res.added_special, special=True)
        else:
            stop = ["\nuser:", "\nsystem:"]
            tokens = llm.tokenize(self._format_prompt(job).encode("utf-8"), add_bos=True)
        return tokens, stop

    def _harmony_answer(self, text: str, max_tokens: int) -> tuple[str, int]:
        """The final answer, capped at the tokens the job asked for. The hidden
        analysis is the miner's cost: it isn't returned or counted."""
        answer = harmony_final(text)
        toks = self._llm.tokenize(answer.encode("utf-8"), add_bos=False, special=False) if answer else []
        if len(toks) > max_tokens:
            toks = toks[:max_tokens]
            answer = self._llm.detokenize(toks).decode("utf-8", errors="ignore").strip()
        return answer, max(1, len(toks))

    def _clean(self, text: str) -> str:
        if self.harmony:
            return harmony_final(text)
        return strip_thinking(text) if self.disable_thinking else text.strip()

    def run_job(self, job: InferenceJob, on_partial=None) -> JobResult:
        """`on_partial(text_so_far)`, if given, is called as the answer grows,
        each time with a longer start of the final `output_text`."""
        if job.reveal_job_id:
            # A spot check asking for one position of an earlier job's trace.
            return JobResult.from_output(
                job_id=job.job_id, miner_id=self.miner_id, model_id=job.model_id or self.model_id,
                output_text="", tokens_generated=0, latency_ms=0.0,
                metrics={"reveal": self.reveal(job.reveal_job_id, job.reveal_positions)},
            )
        if not job_accepted(job.job_kind, job.params):
            raise ValueError(f"this network doesn't run this job (kind {job.job_kind!r}, params {job.params})")
        if job.job_kind != self.job_kind:
            raise ValueError(f"this miner runs {self.job_kind} jobs, not {job.job_kind!r}")
        if self._llm is not None and job.model_id and job.model_id not in self.served_model_ids():
            # Never answer for a model this machine is not running.
            raise ModelNotServedError(
                f"job asks for {job.model_id!r}; this miner serves {self.served_model_ids()}"
            )
        if job.sample_seed >= 0 and job.job_kind == "text":
            from proto.trace import revealable

            # Never take a traced job this miner couldn't answer a spot check for.
            budget = job.max_tokens + (self.reasoning_budget if self.harmony else 0)
            problem = revealable(job.job_id, job.model_id, job.temperature, budget, job.sample_seed)
            if not problem and self._llm is not None and self._engine is None:
                problem = "this miner records no logit traces (N_PARALLEL must be at least 2)"
            with self._trace_lock:
                if not problem and (job.job_id in self._traces or job.job_id in self._running):
                    # A second run would give a different trace (batch noise) and
                    # replace the one already committed to.
                    problem = "this job id was already run here"
                if not problem:
                    self._running.add(job.job_id)  # reserved before running: two at once can't both pass
            if problem:
                raise ValueError(f"refusing the job: {problem}")
        try:
            return self._run_job(job, on_partial)
        finally:
            with self._trace_lock:
                self._running.discard(job.job_id)

    def _run_job(self, job: InferenceJob, on_partial=None) -> JobResult:
        started = time.perf_counter()
        run, prompt_key = self._open(job)
        if job.job_kind == "embed":
            output, tokens = self._run_embed(run)
            backend, trace = ("llama" if self._llm is not None else "mock"), None
        elif self._llm is not None:
            output, tokens, trace = self._run_llama_serialized(run, on_partial)
            backend = "llama"
        else:
            if self.require_gguf:
                raise RuntimeError("REQUIRE_GGUF=1 but no model loaded")
            output, tokens = self._run_mock(run)
            if on_partial is not None:
                # Word by word, so streaming can be tested without a model.
                words = output.split(" ")
                emit = _Partial(on_partial)
                for i in range(1, len(words)):
                    emit(" ".join(words[:i]))
            backend = "mock"
            trace = None
            if run.sample_seed >= 0:
                from proto.trace import toy_trace

                trace = toy_trace(run.prompt, tokens, run.temperature, run.sample_seed)
        latency_ms = (time.perf_counter() - started) * 1000.0
        result = JobResult.from_output(
            job_id=job.job_id,
            miner_id=self.miner_id,
            model_id=job.model_id or self.model_id,
            job_kind=job.job_kind,
            output_text=output,
            tokens_generated=tokens,
            latency_ms=latency_ms,
            payout_address=self.payout_address,
            metrics={
                "backend": backend,
                "model_path": self.model_path,
                "n_threads": self.n_threads,
                "parallel": self.parallel,
            },
        )
        if trace is not None and len(trace):
            result.trace_root, result.trace_len = trace.root(), len(trace)
            self._keep_trace(job.job_id, trace, run.public_params())
        if self.payout_auth is not None:
            result.payout_pubkey, result.payout_sig = self.payout_auth
        if self.identity is not None:
            result.sign(self.identity, job.commitment())
        if prompt_key is not None:
            result.sealed_keys = self._seal_for_committee(job, prompt_key)
        return result

    def reveal(self, job_id: str, positions: list[int]) -> dict[str, Any] | None:
        """The asked-for positions of a recent job's trace, with their proofs,
        signed with the node key (None if the trace is gone)."""
        with self._trace_lock:
            trace = (self._traces.get(job_id) or {}).get("trace")
        positions = [int(p) for p in positions]
        if (trace is None or not positions or len(positions) > 64 or self.identity is None
                or not all(0 <= p < len(trace) for p in positions)):
            return None
        from proto.signing import reveal_hash, reveal_message, sign_with

        out = trace.reveal(positions)
        out["miner_pubkey"], out["signature"] = sign_with(self.identity, reveal_message(
            job_id=job_id, trace_root=trace.root(), positions=positions, reveal_hash=reveal_hash(out)))
        return out

    def checks_pending(self) -> int:
        """Earlier jobs still inside their spot-check window: shutting the
        miner down before this is 0 risks a missed reveal."""
        with self._trace_lock:
            return sum(1 for r in self._traces.values() if not r["settled"])

    def post_due_reveals(self, chain_url: str | list[str], http: Any = None) -> int:
        """Ask the chain which of this miner's recent jobs it selected for a
        spot check, and post those reveals (chain/committee.py). A selected
        job left unrevealed past its deadline costs the miner its pay for the
        job and part of its deposit, so this runs every few seconds and keeps
        posting until the reveal is in a block.

        Every chain URL given is asked. A job is dropped only when every node
        that answered says there is nothing left to do, so one node that lies,
        errors or is down can't keep this miner from revealing through
        another. Returns how many reveals it posted."""
        import httpx

        http = http or httpx
        chains = [c.rstrip("/") for c in ([chain_url] if isinstance(chain_url, str) else chain_url) if c]
        with self._trace_lock:
            waiting = [(j, r) for j, r in self._traces.items() if not r["settled"]]
        posted = 0
        for job_id, rec in waiting:
            try:
                posted += self._reveal_if_due(job_id, rec, chains, http)
            except Exception as exc:  # noqa: BLE001 - one job's trouble must not stop the others
                print(f"[miner] spot-check lookup for {job_id} failed: {exc}")
        return posted

    def _reveal_if_due(self, job_id: str, rec: dict[str, Any], chains: list[str], http: Any) -> int:
        answered = finished = unknown = waiting = posted = 0
        for chain in chains:
            try:
                r = http.get(f"{chain}/work/job/{job_id}", timeout=10)
                if r.status_code == 404:
                    unknown += 1
                    continue
                if r.status_code != 200:
                    continue
                info = r.json()
                spot = info["spot"]
                if not spot.get("known"):
                    waiting += 1  # this node hasn't seen the next block yet; another may have
                    continue
                answered += 1
                if not spot.get("selected") or spot.get("revealed") or int(info["tip"]) > int(spot["deadline"]):
                    finished += 1  # this node: not asked, in a block, or too late to matter
                    continue
                if spot.get("pending"):
                    continue  # accepted there, waiting for a block; checked again next time
                reveal = self.reveal(job_id, spot["positions"])
                if reveal is None:
                    continue
                resp = http.post(f"{chain}/work/reveal", timeout=10, json={
                    "job_height": info["height"], "job_id": job_id, "params": rec["params"], "reveal": reveal})
                if resp.status_code == 200:
                    posted = 1  # and go on: every node that still wants it gets it
                else:
                    print(f"[miner] {chain} refused the reveal for {job_id}: {resp.status_code} {resp.text[:200]}")
            except Exception:  # noqa: BLE001 - that node is down or answering nonsense: try the next
                continue
        if answered and finished == answered and not waiting:
            self._settle(job_id)
        elif not answered and not waiting and unknown and time.time() - rec["at"] > 7200:
            self._settle(job_id)  # never recorded anywhere (rejected, unpaid)
        return posted

    # ---- traces on disk: a restart must not cost the miner its deposit

    def _trace_file(self, job_id: str) -> Path | None:
        if self._trace_dir is None:
            return None
        return self._trace_dir / (hashlib.sha256(job_id.encode()).hexdigest()[:32] + ".json")

    def _keep_trace(self, job_id: str, trace: Any, params: dict[str, Any]) -> None:
        rec = {"trace": trace, "params": params, "at": time.time(), "settled": False}
        with self._trace_lock:
            self._traces[job_id] = rec
            drop: list[str] = []
            # Settled traces go first; an unsettled one only when badly over the limit.
            for jid, r in self._traces.items():
                if len(self._traces) - len(drop) <= self._trace_keep:
                    break
                if r["settled"]:
                    drop.append(jid)
            over = len(self._traces) - len(drop) - 4 * self._trace_keep
            drop.extend(list(j for j in self._traces if j not in drop)[: max(0, over)])
            for jid in drop:
                del self._traces[jid]
        f = self._trace_file(job_id)
        if f is not None:
            try:
                f.write_text(json.dumps({"job_id": job_id, "params": params, "at": rec["at"],
                                         **trace.to_dict()}), "utf-8")
            except OSError as exc:
                print(f"[miner] could not save the trace of {job_id}: {exc}")
        for jid in drop:
            self._forget_file(jid)

    def _forget_file(self, job_id: str) -> None:
        f = self._trace_file(job_id)
        if f is not None:
            f.unlink(missing_ok=True)

    def _settle(self, job_id: str) -> None:
        """The check window is over: drop the trace (it holds the answer's
        tokens) and keep only the job id, so it can't run twice."""
        with self._trace_lock:
            rec = self._traces.get(job_id)
            if rec is not None:
                rec["settled"] = True
                rec["trace"] = None
        self._forget_file(job_id)

    def _load_traces(self) -> None:
        from proto.trace import Trace

        if self._trace_dir is None:
            return
        self._trace_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(self._trace_dir.glob("*.json"), key=lambda x: x.stat().st_mtime):
            try:
                d = json.loads(f.read_text("utf-8"))
                self._traces[d["job_id"]] = {"trace": Trace.from_dict(d), "params": d["params"],
                                             "at": float(d["at"]), "settled": False}
            except Exception:  # noqa: BLE001 - a damaged file must never stop the miner starting
                f.unlink(missing_ok=True)

    def authorize_payout(self, keypair: Any) -> None:
        """Have the payout address's key authorise this miner's node key
        (proto/signing.py miner_auth_message). Penalties fall on the payout
        address, so the chain only credits work its owner has signed for."""
        from proto.signing import miner_auth_message, sign_with

        if self.identity is None:
            raise RuntimeError("no node key to authorise")
        self.payout_auth = sign_with(keypair, miner_auth_message(self.identity.node_id, self.payout_address))

    def _holds_exact_model(self, model_id: str) -> bool:
        """Whether this machine's file is the exact GGUF the registry pins for
        `model_id`. A checker with another build of the "same" model would
        report honest miners as mismatches."""
        pin = registry_flags(model_id).get("gguf_sha256")
        if not pin or self._llm is None:
            return True
        from miner.capacity import model_file_sha256

        # The stamp miner.launch writes after a download, else one hash of the
        # file (kept in memory), so a hand-placed copy counts too.
        return model_file_sha256(self.model_path) == pin

    def spot_check(self, job: InferenceJob, output_text: str, reveal: Any, trace_root: str, trace_len: int,
                   positions: list[int], tokens_generated: int | None = None) -> tuple[bool | None, str]:
        """Check another miner's revealed positions against this machine's
        own model. (True, "ok") = all match; (False, why) = one doesn't;
        (None, why) = can't tell (this machine doesn't hold the model).
        `job` must carry the readable prompt."""
        from proto.trace import check_reveal, compare_logits, model_tolerances, toy_logits

        positions = [int(p) for p in positions]
        bad = check_reveal(reveal, trace_root, trace_len, positions, job.temperature, job.sample_seed)
        if bad:
            return False, bad  # needs no model: anyone can see this
        if job.model_id not in self.served_model_ids() or not self._holds_exact_model(job.model_id):
            return None, f"this machine doesn't hold the exact build of {job.model_id!r}"
        emitted = [int(t) for t in reveal["tokens"]]
        if self._llm is None:
            mine = {p: toy_logits(job.prompt, emitted[:p]) for p in positions}
        else:
            if self._engine is None:
                return None, "this miner runs without the batch engine (N_PARALLEL=1) and can't replay"
            tokens, stop = self._prompt_tokens(job)
            raw = self._llm.detokenize(emitted).decode("utf-8", errors="ignore")
            hit = next((s for s in stop if s and s in raw), None)
            if hit is not None:
                raw = raw[: raw.index(hit)]
            text, n = self._final_answer(raw, len(emitted), job)
            if text != output_text:
                return False, "the answer is not what the committed tokens spell"
            if tokens_generated is not None and int(tokens_generated) != n:
                return False, f"{tokens_generated} tokens were billed; the committed tokens give {n}"
            with self._count_lock:
                self.in_flight += 1
            try:
                mine = self._engine.logits_at(tokens, emitted, positions)  # one replay for all of them
            finally:
                with self._count_lock:
                    self.in_flight -= 1
            if uses_grammar(self._chat(job), self.harmony):
                # JSON mode: the miner had to penalise what the grammar forbade, so do the same.
                from miner.batch_engine import GrammarError, penalize

                try:
                    masks = self._engine.grammar_masks(JSON_GBNF, emitted, positions)
                except GrammarError as exc:
                    return False, f"the committed tokens break the job's JSON grammar: {exc}"
                mine = {p: penalize(mine[p], masks[p]) for p in positions}
        tol, mean_tol = model_tolerances(registry_flags(job.model_id))
        for leaf in reveal["leaves"]:
            diff = compare_logits(leaf["ids"], leaf["logits"], mine[int(leaf["position"])], tol, mean_tol)
            if diff:
                return False, f"position {leaf['position']}: {diff}"
        return True, "ok"

    def _open(self, job: InferenceJob) -> tuple[InferenceJob, bytes | None]:
        """The job with its prompt readable, and the prompt key if it was sealed."""
        if not job.sealed_prompt:
            return job, None
        if self.identity is None:
            raise RuntimeError("sealed prompt, but this miner has no node key to open it")
        from proto.sealing import decrypt_prompt, enc_private_for, open_sealed

        k = open_sealed(enc_private_for(self.identity), job.prompt_key)
        return job.opened(decrypt_prompt(job.sealed_prompt, k)), k

    def _seal_for_committee(self, job: InferenceJob, k: bytes) -> dict[str, str]:
        """Seal the prompt key to each committee member whose encryption key is
        signed by its own validator key. With CHAIN_URL set, members must also
        be on the committee the chain drew, so a gateway can't add itself."""
        from proto.sealing import enc_key_ok, seal
        from proto.signing import validator_address

        drawn = self._chain_committee(job)
        out: dict[str, str] = {}
        for m in job.committee:
            try:
                ok = (validator_address(m["validator_pubkey"]) == m["validator_id"]
                      and enc_key_ok(m["validator_pubkey"], m["enc_pubkey"], m["enc_sig"])
                      and (drawn is None or m["validator_id"] in drawn))
            except (KeyError, ValueError):
                ok = False
            if ok:
                out[m["validator_id"]] = seal(m["enc_pubkey"], k)
        return out

    def _chain_committee(self, job: InferenceJob) -> set[str] | None:
        chain = os.getenv("CHAIN_URL", "")
        if not chain:
            return None
        import httpx

        r = httpx.get(f"{chain.rstrip('/')}/work/committee", timeout=10.0, params={
            "job_commitment": job.commitment(), "payout_address": self.payout_address,
            "seed_height": job.seed_height})
        c = r.json().get("committee") if r.status_code == 200 else None
        return set(c["candidates"]) if c else set()

    def _format_prompt(self, job: InferenceJob) -> str:
        """A plain-text chat prompt, for a model without a chat template."""
        lines = [f"{m['role']}: {m['content']}" for m in chat_messages(job.prompt)]
        return "\n".join(lines) + "\nassistant:"

    def _run_llama(self, job: InferenceJob) -> tuple[str, int]:
        assert self._llm is not None
        prompt = self._format_prompt(job)
        # Prefer chat API when available (many instruction GGUFs)
        if hasattr(self._llm, "create_chat_completion"):
            try:
                cp = self._chat(job)
                messages = chat_messages(job.prompt)
                if self.disable_thinking:
                    # Qwen3's soft switch; the chat API can't take enable_thinking.
                    messages[-1] = {**messages[-1], "content": messages[-1]["content"] + " /no_think"}
                extra: dict[str, Any] = {}
                if self.tool_format and template_tools(cp):
                    extra["tools"] = template_tools(cp)
                if uses_grammar(cp, self.harmony):
                    extra["response_format"] = {"type": "json_object"}
                result = self._llm.create_chat_completion(
                    messages=messages,
                    temperature=job.temperature,
                    max_tokens=job.max_tokens,
                    **extra,
                )
                raw = result["choices"][0]["message"]["content"] or ""
                usage = result.get("usage") or {}
                tokens = int(usage.get("completion_tokens") or max(1, len(raw.split())))
                return self._final_answer(raw, tokens, job)
            except Exception:  # noqa: BLE001 — fall through to completion
                pass

        result = self._llm(
            prompt,
            max_tokens=job.max_tokens,
            temperature=job.temperature,
            echo=False,
            stop=["\nuser:", "\nsystem:"],
        )
        raw = result["choices"][0]["text"]
        usage = result.get("usage") or {}
        tokens = int(usage.get("completion_tokens") or max(1, len(raw.split())))
        return self._final_answer(raw, tokens, job)

    def _run_mock(self, job: InferenceJob) -> tuple[str, int]:
        """A deterministic answer in the shape the job asks for: plain text, a
        JSON object (JSON mode), or a call to the first tool (tool jobs whose
        last message is the user's)."""
        cp = self._chat(job)
        digest = hashlib.sha256(f"{job.job_id}:{job.prompt}".encode()).hexdigest()[:12]
        prompt_snip = " ".join(cp.text().strip().split()[:24])
        text = (
            f"PoUW mock completion [{digest}]. "
            f"Addressing: {prompt_snip}. "
            f"This response is generated by {self.miner_id} for useful-work attestation."
        )
        if cp.json_mode:
            text = json.dumps({"answer": text, "miner": self.miner_id})
        tokens = max(8, min(job.max_tokens, len(text.split())))
        if cp.uses_tools:
            if cp.messages[-1]["role"] == "user":
                fn = cp.tools[0]["function"]
                args = _mock_arguments(fn.get("parameters") or {})
                raw = f'<tool_call>\n{json.dumps({"name": fn["name"], "arguments": args})}\n</tool_call>'
                content, calls = parse_tool_calls(raw, "hermes", cp, job.prompt)
                return encode_tool_output(content, calls), tokens
            return encode_tool_output(text, []), tokens
        return text, tokens

    # ------------------------------------------------------------ embeddings

    def _embed_tokens(self, inputs: list[str]) -> int:
        if self._llm is None:
            return sum(max(1, len(x.split())) for x in inputs)
        return sum(len(self._llm.tokenize(x.encode("utf-8"), add_bos=True, special=False)) for x in inputs)

    def embed_vectors(self, model_id: str, inputs: list[str]) -> list[list[float]] | None:
        """This machine's own vectors for `inputs`, or None if it doesn't hold
        `model_id` (what a validator recomputes with, docs/BUILDERS.md)."""
        if (self.job_kind != "embed" or model_id not in self.served_model_ids()
                or not self._holds_exact_model(model_id)):
            return None
        if self._llm is None:
            return [_mock_vector(x) for x in inputs]
        with self._llm_lock:
            out = self._llm.embed(inputs, normalize=True)
        return [list(map(float, v)) for v in out]

    def _run_embed(self, job: InferenceJob) -> tuple[str, int]:
        """(answer, input tokens) of an embedding job. Refuses input longer
        than the tokens it was paid for."""
        try:
            inputs = parse_embed(job.prompt)
        except ChatError as exc:
            raise ValueError(f"refusing the job: {exc}") from exc
        tokens = self._embed_tokens(inputs)
        if tokens > job.max_tokens:
            raise ValueError(f"refusing the job: the input is {tokens} tokens; {job.max_tokens} were paid for")
        if self._llm is None and self.require_gguf:
            raise RuntimeError("REQUIRE_GGUF=1 but no model loaded")
        if self._llm is None:
            vectors = [_mock_vector(x) for x in inputs]
        else:
            with self._count_lock:
                if self.in_flight >= 1 + self.max_queue:
                    raise MinerBusyError(f"miner busy: {self.in_flight} jobs in flight")
                self.in_flight += 1
            try:
                with self._llm_lock:
                    vectors = [list(map(float, v)) for v in self._llm.embed(inputs, normalize=True)]
            finally:
                with self._count_lock:
                    self.in_flight -= 1
        return encode_embeddings(vectors), max(1, tokens)


def _mock_arguments(schema: dict[str, Any]) -> dict[str, Any]:
    """The mock backend's tool arguments: a placeholder for each required one."""
    blank = {"string": "mock", "integer": 0, "number": 0, "boolean": False, "array": [], "object": {}}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    out: dict[str, Any] = {}
    for key in schema.get("required") or []:
        kind = (props.get(key) or {}).get("type", "string")
        out[key] = blank.get(kind if isinstance(kind, str) else "string", "mock")
    return out


def _mock_vector(text: str, dim: int = 16) -> list[float]:
    """The mock backend's "embedding": a pure function of the text."""
    d = hashlib.sha256(text.encode("utf-8")).digest()
    v = [(b - 127.5) / 127.5 for b in d[:dim]]
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


def main() -> None:
    import json
    import sys

    worker = MinerWorker()
    print(json.dumps({"status": worker.status()}, indent=2), flush=True)
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        prompt = "Explain useful proof of work in one sentence."
    job = InferenceJob(model_id=worker.model_id, prompt=prompt, max_tokens=128)
    result = worker.run_job(job)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
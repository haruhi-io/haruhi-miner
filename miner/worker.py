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

from proto.schemas import InferenceJob, JobResult


class ModelNotServedError(ValueError):
    """Raised when a job names a model this miner does not run."""


class MinerBusyError(RuntimeError):
    """The queue for the loaded model is full; the caller should retry elsewhere."""


SYSTEM_PROMPT = "You are a helpful assistant on the PoUW mineable network."
_ROLES = ("system", "user", "assistant")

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


# gpt-oss speaks the "harmony" format: an analysis channel (its reasoning),
# then the answer on the final channel. Only the final channel is the answer.
_HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_ENDS = ("<|return|>", "<|end|>", "<|start|>", "<|call|>")


def harmony_final(text: str) -> str:
    """The final-channel answer from harmony output; "" if the model never got
    to one (it spent its whole budget reasoning)."""
    i = text.rfind(_HARMONY_FINAL)
    if i < 0:
        return "" if "<|channel|>" in text else text.strip()
    out = text[i + len(_HARMONY_FINAL):]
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


def chat_messages(prompt: str) -> list[dict[str, str]]:
    """The gateway sends chats flattened as "role: text" lines. Turn them back
    into messages so the model's own chat template is used (a raw "user: ..."
    completion makes small models echo roles or ramble)."""
    msgs: list[dict[str, str]] = []
    if prompt.lstrip().startswith(tuple(r + ":" for r in _ROLES)):
        for line in prompt.strip().split("\n"):
            head, sep, rest = line.partition(":")
            if sep and head.strip() in _ROLES:
                msgs.append({"role": head.strip(), "content": rest.strip()})
            elif msgs:
                msgs[-1]["content"] += "\n" + line
    if not msgs:
        msgs = [{"role": "user", "content": prompt}]
    if msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    return msgs


class MinerWorker:
    def __init__(
        self,
        miner_id: str | None = None,
        model_path: str | None = None,
        model_id: str | None = None,
        require_gguf: bool | None = None,
        payout_address: str | None = None,
    ) -> None:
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
        self.n_gpu_layers = int(os.getenv("N_GPU_LAYERS") or 0)  # CPU default
        self._llm: Any = None
        self._load_error: str | None = None
        self.backend = "mock"
        # llama.cpp model objects are not thread-safe: concurrent calls crash
        # the process. One job runs at a time; up to MAX_QUEUE more may wait.
        self._llm_lock = threading.Lock()
        self._count_lock = threading.Lock()
        self.in_flight = 0  # running + waiting
        self.max_queue = int(os.getenv("MAX_QUEUE") or 4)
        # Continuous batching (ROADMAP 1.6h): generate this many jobs at once
        # in one llama.cpp context. 1 = the old one-at-a-time path.
        self.n_parallel = max(1, int(os.getenv("N_PARALLEL") or 4))
        self._engine: Any = None
        self._chat_formatter: Any = None
        flags = registry_flags(self.model_id)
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
                f"(n_ctx={self.n_ctx}, n_threads={self.n_threads}, "
                f"n_gpu_layers={self.n_gpu_layers})"
            )
            batched = self.n_parallel > 1
            self._llm = Llama(
                model_path=str(p),
                # With batching, this context only serves tokenize/detokenize;
                # the engine opens its own n_parallel x n_ctx context.
                n_ctx=256 if batched else self.n_ctx,
                n_threads=self.n_threads,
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
        from wallet.network import looks_like_address

        if looks_like_address(addr):
            from wallet.address import is_valid_address

            if not is_valid_address(addr):
                raise ValueError(f"invalid MINER_ADDRESS: {addr}")
        return addr

    def served_model_ids(self) -> list[str]:
        from miner.capacity import served_model_ids

        return served_model_ids(self.model_id, self.model_path, self.backend)

    def _run_llama_serialized(self, job: InferenceJob) -> tuple[str, int]:
        with self._count_lock:
            # `parallel` running + max_queue waiting
            if self.in_flight >= self.parallel + self.max_queue:
                raise MinerBusyError(f"miner busy: {self.in_flight} jobs in flight")
            self.in_flight += 1
        try:
            if self._engine is not None:
                return self._run_llama_batched(job)
            with self._llm_lock:
                return self._run_llama(job)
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
        llm = self._llm
        if self._chat_formatter is not None:
            res = self._chat_formatter(messages=chat_messages(job.prompt))
            stop = res.stop if isinstance(res.stop, list) else ([res.stop] if res.stop else [])
            prompt = res.prompt + (EMPTY_THINK if self.disable_thinking else "")
            if self.reasoning_effort:
                # The gpt-oss template writes its default effort into the system message.
                prompt = prompt.replace("Reasoning: medium", f"Reasoning: {self.reasoning_effort}", 1)
            tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=not res.added_special, special=True)
        else:
            stop = ["\nuser:", "\nsystem:"]
            tokens = llm.tokenize(self._format_prompt(job).encode("utf-8"), add_bos=True)
        budget = job.max_tokens + (self.reasoning_budget if self.harmony else 0)
        text, n = self._engine.submit(tokens, budget, temperature=job.temperature, stop=stop)
        if self.harmony:
            return self._harmony_answer(text, job.max_tokens)
        return self._clean(text), max(1, n)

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

    def run_job(self, job: InferenceJob) -> JobResult:
        if self._llm is not None and job.model_id and job.model_id not in self.served_model_ids():
            # Never answer for a model this machine is not running.
            raise ModelNotServedError(
                f"job asks for {job.model_id!r}; this miner serves {self.served_model_ids()}"
            )
        started = time.perf_counter()
        if self._llm is not None:
            output, tokens = self._run_llama_serialized(job)
            backend = "llama"
        else:
            if self.require_gguf:
                raise RuntimeError("REQUIRE_GGUF=1 but no model loaded")
            output, tokens = self._run_mock(job)
            backend = "mock"
        latency_ms = (time.perf_counter() - started) * 1000.0
        return JobResult.from_output(
            job_id=job.job_id,
            miner_id=self.miner_id,
            model_id=job.model_id or self.model_id,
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

    def _format_prompt(self, job: InferenceJob) -> str:
        """Turn gateway-style 'role: text' blobs into a simple chat prompt."""
        text = job.prompt.strip()
        if "\n" in text and (": " in text.split("\n", 1)[0]):
            # Already multi-turn from gateway
            return (
                "You are a helpful assistant on the PoUW network. "
                "Answer clearly and completely.\n\n"
                f"{text}\nassistant:"
            )
        return (
            "You are a helpful assistant on the PoUW network. "
            "Answer clearly and completely.\n\n"
            f"user: {text}\nassistant:"
        )

    def _run_llama(self, job: InferenceJob) -> tuple[str, int]:
        assert self._llm is not None
        prompt = self._format_prompt(job)
        # Prefer chat API when available (many instruction GGUFs)
        if hasattr(self._llm, "create_chat_completion"):
            try:
                messages = chat_messages(job.prompt)
                if self.disable_thinking:
                    # Qwen3's soft switch; the chat API can't take enable_thinking.
                    messages[-1] = {**messages[-1], "content": messages[-1]["content"] + " /no_think"}
                result = self._llm.create_chat_completion(
                    messages=messages,
                    temperature=job.temperature,
                    max_tokens=job.max_tokens,
                )
                text = self._clean(result["choices"][0]["message"]["content"] or "")
                usage = result.get("usage") or {}
                tokens = int(
                    usage.get("completion_tokens")
                    or max(1, len(text.split()))
                )
                return text, tokens
            except Exception:  # noqa: BLE001 — fall through to completion
                pass

        result = self._llm(
            prompt,
            max_tokens=job.max_tokens,
            temperature=job.temperature,
            echo=False,
            stop=["\nuser:", "\nsystem:"],
        )
        text = self._clean(result["choices"][0]["text"])
        usage = result.get("usage") or {}
        tokens = int(usage.get("completion_tokens") or max(1, len(text.split())))
        return text, tokens

    def _run_mock(self, job: InferenceJob) -> tuple[str, int]:
        digest = hashlib.sha256(f"{job.job_id}:{job.prompt}".encode()).hexdigest()[:12]
        prompt_snip = " ".join(job.prompt.strip().split()[:24])
        text = (
            f"PoUW mock completion [{digest}]. "
            f"Addressing: {prompt_snip}. "
            f"This response is generated by {self.miner_id} for useful-work attestation."
        )
        tokens = max(8, min(job.max_tokens, len(text.split())))
        return text, tokens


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
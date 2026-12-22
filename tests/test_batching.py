"""Continuous batching: several jobs generated at once."""

from __future__ import annotations

import importlib.util
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from miner.worker import MinerBusyError, MinerWorker
from proto.capacity import CapacityOffer
from proto.schemas import InferenceJob

TINY = Path(__file__).resolve().parents[1] / "models" / "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
HAVE_MODEL = TINY.is_file() and importlib.util.find_spec("llama_cpp") is not None


class FakeEngine:
    """Stands in for BatchEngine: runs up to n_parallel jobs truly at once."""

    def __init__(self, n_parallel: int, delay: float = 0.15) -> None:
        self.n_parallel = n_parallel
        self.delay = delay
        self.active = self.max_active = 0
        self._lock = threading.Lock()

    def submit(self, tokens, max_tokens, temperature=0.7, stop=None):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return " batched answer about memory and CPUs", 6


class FakeTokLlama:
    metadata: dict = {}

    def tokenize(self, b, add_bos=True, special=False):
        return list(range(1, 1 + len(b.split())))


def batched_worker(n_parallel: int, max_queue: int) -> tuple[MinerWorker, FakeEngine]:
    w = MinerWorker(miner_id="m", model_id="tinyllama-1.1b-q4", model_path="", require_gguf=False)
    eng = FakeEngine(n_parallel)
    w._llm, w.backend, w._engine, w.max_queue = FakeTokLlama(), "llama", eng, max_queue
    return w, eng


def job() -> InferenceJob:
    return InferenceJob(model_id="tinyllama-1.1b-q4", prompt="Why do computers need memory?", max_tokens=32)


class OfferTests(unittest.TestCase):
    def test_full_counts_parallel_slots(self) -> None:
        o = CapacityOffer(miner_id="m", endpoint="http://x", ram_gb=16, in_flight=4, max_queue=4)
        self.assertFalse(o.full)  # 1 slot + 4 waiting: room for one more
        o.in_flight = 5
        self.assertTrue(o.full)
        o.parallel = 4
        self.assertFalse(o.full)
        o.in_flight = 8
        self.assertTrue(o.full)
        self.assertEqual(o.load, 2.0)


class BatchedWorkerTests(unittest.TestCase):
    def test_jobs_run_together(self) -> None:
        w, eng = batched_worker(n_parallel=4, max_queue=4)
        self.assertEqual(w.parallel, 4)
        t = time.perf_counter()
        with ThreadPoolExecutor(4) as ex:
            results = list(ex.map(lambda _: w.run_job(job()), range(4)))
        self.assertLess(time.perf_counter() - t, 0.15 * 3)  # not one after another
        self.assertEqual(eng.max_active, 4)
        self.assertTrue(all(r.metrics["parallel"] == 4 for r in results))
        self.assertEqual(w.in_flight, 0)

    def test_busy_after_slots_plus_queue(self) -> None:
        w, _ = batched_worker(n_parallel=2, max_queue=1)
        outcomes: list[str] = []

        def go(_):
            try:
                w.run_job(job())
                outcomes.append("ok")
            except MinerBusyError:
                outcomes.append("busy")

        with ThreadPoolExecutor(6) as ex:
            list(ex.map(go, range(6)))
        self.assertIn("busy", outcomes)
        self.assertGreaterEqual(outcomes.count("ok"), 3)  # 2 running + 1 waiting


@unittest.skipUnless(HAVE_MODEL, "TinyLlama GGUF or llama_cpp missing")
class RealEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from llama_cpp import Llama

        from miner.batch_engine import BatchEngine

        cls.llm = Llama(str(TINY), n_ctx=256, verbose=False)
        cls.eng = BatchEngine(cls.llm, n_parallel=4, n_ctx_per_seq=512)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.eng.close()

    def toks(self, s: str) -> list[int]:
        return self.llm.tokenize(s.encode(), add_bos=True)

    def test_many_requests_share_steps(self) -> None:
        prompts = [f"Write a long story about robot number {i} who learns to paint. Chapter 1:" for i in range(6)]
        before = self.eng.steps
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(lambda p: self.eng.submit(self.toks(p), 24, temperature=0.8), prompts))
        total = sum(n for _, n in out)
        self.assertTrue(all(0 < n <= 24 and text for text, n in out), out)
        # Batching: far fewer decode steps than tokens generated.
        self.assertLess(self.eng.steps - before, total * 0.6)

    def test_text_is_reported_as_it_grows(self) -> None:
        seen: list[str] = []
        req = self.eng.generate(self.toks("Write a short poem about the sea:"), 24, temperature=0.0,
                                on_text=seen.append)
        self.assertGreater(len(seen), 2)
        self.assertTrue(all(req.text.startswith(s) or s.startswith(req.text) for s in seen))

    def test_greedy_alone_is_repeatable(self) -> None:
        a = self.eng.submit(self.toks("The capital of France is"), 12, temperature=0.0)
        b = self.eng.submit(self.toks("The capital of France is"), 12, temperature=0.0)
        self.assertEqual(a, b)
        self.assertIn("Paris", a[0])

    def test_stop_string_and_limits(self) -> None:
        text, _ = self.eng.submit(self.toks("Count: 1, 2, 3, 4,"), 32, temperature=0.0, stop=[" 7"])
        self.assertNotIn(" 7", text)
        with self.assertRaises(ValueError):
            self.eng.submit(list(range(1, 600)), 8)  # longer than n_ctx_per_seq

    def test_worker_end_to_end(self) -> None:
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"N_PARALLEL": "3", "N_CTX": "512"}):
            w = MinerWorker(model_path=str(TINY), model_id="tinyllama-1.1b-q4", require_gguf=True)
        try:
            self.assertEqual(w.status()["parallel"], 3)
            jobs = [
                InferenceJob(model_id="tinyllama-1.1b-q4", prompt=f"Name a color number {i}.", max_tokens=16)
                for i in range(3)
            ] + [InferenceJob(model_id="tinyllama-1.1b-q4", prompt="user: hi\nassistant: hello\nuser: name a fruit", max_tokens=16)]
            with ThreadPoolExecutor(4) as ex:
                results = list(ex.map(w.run_job, jobs))
            self.assertTrue(all(r.output_text and r.tokens_generated > 0 for r in results))
        finally:
            w._engine.close()


if __name__ == "__main__":
    unittest.main()

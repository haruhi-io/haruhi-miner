"""Thinking off for reasoning models (Qwen3, GO-LIVE 3.14)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from miner.worker import EMPTY_THINK, MinerWorker, registry_flags, strip_thinking
from proto.schemas import InferenceJob

REGISTRY = Path(__file__).resolve().parents[1] / "config" / "model_registry.json"


class StripTests(unittest.TestCase):
    def test_strips_closed_and_unclosed_blocks(self) -> None:
        self.assertEqual(strip_thinking("<think>\n\n</think>\n\nParis."), "Paris.")
        self.assertEqual(strip_thinking("<think>hmm, France...</think>Paris."), "Paris.")
        # Cut off by max_tokens mid-thought: nothing of the thought is kept.
        self.assertEqual(strip_thinking("<think>still going and going"), "")
        self.assertEqual(strip_thinking("No tags here."), "No tags here.")


class RegistryPinTests(unittest.TestCase):
    def test_8b_is_qwen3_pinned_with_thinking_off(self) -> None:
        m = registry_flags("pouw-cpu-8b")
        self.assertTrue(m["disable_thinking"])
        self.assertEqual(m["license"], "apache-2.0")
        self.assertEqual(len(m["gguf_sha256"]), 64)
        self.assertEqual(m["download"]["repo"], "Qwen/Qwen3-8B-GGUF")
        self.assertEqual(len(m["download"]["revision"]), 40)  # a commit, not a branch
        self.assertEqual(m["shard"]["layers"], 36)

    def test_every_download_is_hash_pinned(self) -> None:
        for m in json.loads(REGISTRY.read_text("utf-8"))["models"]:
            if "download" in m:
                self.assertTrue(m.get("gguf_sha256"), m["model_id"])

    def test_unknown_model_has_no_flags(self) -> None:
        self.assertEqual(registry_flags("no-such-model"), {})
        self.assertFalse(MinerWorker(model_id="tinyllama-1.1b-q4", model_path="",
                                     require_gguf=False).disable_thinking)


class _FakeEngine:
    def __init__(self, reply: str) -> None:
        self.reply, self.prompt = reply, None

    def submit(self, tokens, max_tokens, temperature, stop):
        self.prompt = tokens
        return self.reply, 7


class BatchedPromptTests(unittest.TestCase):
    def run_job(self, model_id: str, reply: str) -> tuple[str, str]:
        w = MinerWorker(model_id=model_id, model_path="", require_gguf=False)
        w._llm = SimpleNamespace(tokenize=lambda b, add_bos, special=False: b.decode())
        w._chat_formatter = lambda messages: SimpleNamespace(
            prompt="<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", stop=None,
            added_special=True)
        w._engine = _FakeEngine(reply)
        text, _ = w._run_llama_batched(InferenceJob(job_id="j", prompt="hi", max_tokens=16,
                                                    model_id=model_id))
        return w._engine.prompt, text

    def test_qwen3_gets_empty_think_block_and_clean_output(self) -> None:
        prompt, text = self.run_job("pouw-cpu-8b", "<think>\n\n</think>\n\nHello!")
        self.assertTrue(prompt.endswith("assistant\n" + EMPTY_THINK))
        self.assertEqual(text, "Hello!")

    def test_other_models_unchanged(self) -> None:
        prompt, text = self.run_job("tinyllama-1.1b-q4", " Hello! ")
        self.assertTrue(prompt.endswith("assistant\n"))
        self.assertNotIn("<think>", prompt)
        self.assertEqual(text, "Hello!")


if __name__ == "__main__":
    unittest.main()

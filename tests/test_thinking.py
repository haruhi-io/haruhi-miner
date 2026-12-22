"""Thinking off for reasoning models (Qwen3)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from miner.worker import EMPTY_THINK, MinerWorker, harmony_final, registry_flags, strip_thinking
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


HARMONY_REPLY = ("<|channel|>analysis<|message|>User wants a greeting. Keep it short.<|end|>"
                 "<|start|>assistant<|channel|>final<|message|>Hello there, friend!<|return|>")


class _WordLLM:
    """Tokenizer stand-in: one token per word."""

    def tokenize(self, b, add_bos, special=False):
        return b.decode().split()

    def detokenize(self, toks):
        return " ".join(toks).encode()


class HarmonyTests(unittest.TestCase):
    def test_final_channel_only(self) -> None:
        self.assertEqual(harmony_final(HARMONY_REPLY), "Hello there, friend!")
        # Budget ran out while still reasoning: no answer at all, never the analysis.
        self.assertEqual(harmony_final("<|channel|>analysis<|message|>Thinking about"), "")
        self.assertEqual(harmony_final("Plain answer."), "Plain answer.")
        # A structured answer names its format in the header (seen from gpt-oss-120b in JSON mode).
        raw = ('<|channel|>analysis<|message|>Need JSON.<|end|><|start|>assistant<|channel|>final '
               '<|constrain|>commentary<|message|>{"answer": ["Red", "Green", "Blue"]}')
        self.assertEqual(harmony_final(raw), '{"answer": ["Red", "Green", "Blue"]}')
        self.assertEqual(harmony_final("<|channel|>final <|constrain|>json<|message|>{}<|return|>"), "{}")

    def test_registry_pin(self) -> None:
        m = registry_flags("gpt-oss-120b")
        self.assertTrue(m["harmony"])
        self.assertEqual(m["reasoning_effort"], "low")
        self.assertEqual(m["work_weight"], 11)  # round(sqrt(117))
        self.assertEqual(len(m["gguf_sha256"]), 64)
        self.assertEqual(len(m["download"]["revision"]), 40)

    def run_job(self, reply: str, max_tokens: int = 16):
        w = MinerWorker(model_id="gpt-oss-120b", model_path="", require_gguf=False)
        w._llm = _WordLLM()
        w._chat_formatter = lambda messages: SimpleNamespace(
            prompt="<|start|>system<|message|>Reasoning: medium\n\n<|end|><|start|>user<|message|>hi<|end|>"
                   "<|start|>assistant", stop=None, added_special=True)
        engine = SimpleNamespace(seen={})

        def submit(tokens, budget, temperature, stop):
            engine.seen.update(prompt=" ".join(tokens), budget=budget)
            return reply, 40

        engine.submit = submit
        w._engine = engine
        text, n = w._run_llama_batched(InferenceJob(job_id="j", prompt="hi", max_tokens=max_tokens,
                                                    model_id="gpt-oss-120b"))
        return engine.seen, text, n

    def test_low_effort_extra_budget_and_counted_answer(self) -> None:
        seen, text, n = self.run_job(HARMONY_REPLY)
        self.assertIn("Reasoning: low", seen["prompt"])
        self.assertNotIn("Reasoning: medium", seen["prompt"])
        self.assertEqual(seen["budget"], 16 + 512)  # the analysis gets its own room
        self.assertEqual(text, "Hello there, friend!")
        self.assertEqual(n, 3)  # only the answer's tokens count, not the 40 generated

    def test_answer_capped_at_max_tokens(self) -> None:
        _, text, n = self.run_job(HARMONY_REPLY, max_tokens=2)
        self.assertEqual((text, n), ("Hello there,", 2))


if __name__ == "__main__":
    unittest.main()

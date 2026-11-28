"""Miner backend selection: mock by default, GGUF when MODEL_PATH works."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from miner.worker import MinerWorker
from proto.schemas import InferenceJob


class MinerBackendTests(unittest.TestCase):
    def test_mock_by_default(self) -> None:
        with mock.patch.dict(os.environ, {"MODEL_PATH": "", "REQUIRE_GGUF": "0"}, clear=False):
            # Ensure empty MODEL_PATH
            w = MinerWorker(model_path="", require_gguf=False)
            self.assertEqual(w.backend, "mock")
            result = w.run_job(InferenceJob(model_id="m", prompt="What is PoUW mining?"))
            self.assertEqual(result.metrics["backend"], "mock")
            self.assertIn("PoUW mock", result.output_text)

    def test_require_gguf_without_path_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            MinerWorker(model_path="", require_gguf=True)

    def test_missing_file_falls_back_unless_required(self) -> None:
        missing = str(Path(tempfile.gettempdir()) / "no-such-pouw-model.gguf")
        w = MinerWorker(model_path=missing, require_gguf=False)
        self.assertEqual(w.backend, "mock")
        self.assertIsNotNone(w._load_error)

    def test_missing_file_required_raises(self) -> None:
        missing = str(Path(tempfile.gettempdir()) / "no-such-pouw-model.gguf")
        with self.assertRaises(FileNotFoundError):
            MinerWorker(model_path=missing, require_gguf=True)

    @unittest.skipUnless(
        os.getenv("MODEL_PATH") and Path(os.getenv("MODEL_PATH", "")).is_file(),
        "set MODEL_PATH to a real .gguf to run live inference smoke",
    )
    def test_live_gguf_inference(self) -> None:
        w = MinerWorker(require_gguf=True)
        self.assertEqual(w.backend, "llama")
        result = w.run_job(
            InferenceJob(
                model_id=w.model_id,
                prompt="Say hello in one short sentence.",
                max_tokens=32,
                temperature=0.2,
            )
        )
        self.assertEqual(result.metrics["backend"], "llama")
        self.assertGreater(len(result.output_text.strip()), 5)


if __name__ == "__main__":
    unittest.main()
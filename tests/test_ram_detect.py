"""Advertised RAM: detected from the machine; MINER_RAM_GB may only lower it."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from miner import capacity


class RamDetectTests(unittest.TestCase):
    def _detect(self, detected: float | None, env: str | None) -> float:
        environ = {k: v for k, v in os.environ.items() if k != "MINER_RAM_GB"}
        if env is not None:
            environ["MINER_RAM_GB"] = env
        with mock.patch.object(capacity, "_machine_ram_gb", return_value=detected), \
                mock.patch.dict(os.environ, environ, clear=True):
            return capacity._detect_ram_gb()

    def test_uses_detected_ram(self) -> None:
        self.assertEqual(self._detect(123.6, None), 123.6)

    def test_override_can_lower(self) -> None:
        self.assertEqual(self._detect(123.6, "64"), 64.0)

    def test_override_cannot_raise_above_detected(self) -> None:
        self.assertEqual(self._detect(16.0, "512"), 16.0)

    def test_override_used_when_detection_fails(self) -> None:
        self.assertEqual(self._detect(None, "32"), 32.0)

    def test_default_when_nothing_known(self) -> None:
        self.assertEqual(self._detect(None, None), 8.0)

    def test_machine_ram_reads_something_here(self) -> None:
        # psutil or /proc/meminfo on CI; on bare Windows without psutil, None is fine.
        got = capacity._machine_ram_gb()
        self.assertTrue(got is None or got > 0)


if __name__ == "__main__":
    unittest.main()

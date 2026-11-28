"""RewardLedger: concurrent settlement must not reuse a height."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from ledger.rewards import RewardLedger
from proto.schemas import Attestation


def _att(i: int) -> Attestation:
    return Attestation(
        job_id=f"job-{i}", miner_id="m-1", output_hash="00" * 32, votes=[], quorum_passed=True, accept_ratio=1.0
    )


class LedgerConcurrencyTests(unittest.TestCase):
    def test_concurrent_settlements_get_distinct_heights(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ledger = RewardLedger(Path(tmp) / "rewards.db")
            errors: list[BaseException] = []
            start = threading.Barrier(8)

            def settle(base: int) -> None:
                start.wait()
                for k in range(25):
                    try:
                        ledger.settle_from_attestation(_att(base * 100 + k), 1)
                    except BaseException as exc:  # noqa: BLE001
                        errors.append(exc)

            ts = [threading.Thread(target=settle, args=(n,)) for n in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(30)
            try:
                self.assertEqual(errors, [])
                heights = [r.height for r in ledger.recent(limit=1000)]
                self.assertEqual(sorted(heights), list(range(1, 201)))
                self.assertEqual(ledger.balance("m-1"), 200)
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()

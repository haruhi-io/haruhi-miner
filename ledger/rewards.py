"""Append-only SQLite reward log mimicking PoUW coinbase payouts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

from proto.schemas import Attestation, RewardRecord


class RewardLedger:
    def __init__(self, db_path: str | Path = "data/rewards.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rewards (
                    height INTEGER PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    miner_id TEXT NOT NULL,
                    atoms INTEGER NOT NULL,
                    work_root TEXT NOT NULL,
                    block_hash TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS balances (
                    miner_id TEXT PRIMARY KEY,
                    atoms INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escrow (
                    job_id TEXT PRIMARY KEY,
                    requester TEXT NOT NULL,
                    atoms INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def next_height(self) -> int:
        with self._lock:
            row = self._connect().execute(
                "SELECT COALESCE(MAX(height), 0) AS h FROM rewards"
            ).fetchone()
            return int(row["h"]) + 1

    def prune_escrow(self, older_than_s: float) -> int:
        """Forget escrow rows (who paid for which job) older than this (GO-LIVE 1.9)."""
        with self._lock:
            cur = self._connect().execute("DELETE FROM escrow WHERE created_at < ?", (time.time() - older_than_s,))
            self._connect().commit()
            return cur.rowcount

    def scrub_requesters(self, to_id) -> int:
        """Replace any stored requester that isn't already an id with `to_id(requester)`.
        Older gateways stored the API key itself here."""
        with self._lock:
            conn = self._connect()
            rows = conn.execute("SELECT DISTINCT requester FROM escrow").fetchall()
            n = 0
            for (req,) in rows:
                new = to_id(req)
                if new != req:
                    n += conn.execute("UPDATE escrow SET requester = ? WHERE requester = ?", (new, req)).rowcount
            conn.commit()
            return n

    def lock_escrow(self, job_id: str, requester: str, atoms: int) -> None:
        with self._lock:
            self._connect().execute(
                "INSERT OR REPLACE INTO escrow (job_id, requester, atoms, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (job_id, requester, atoms, "locked", time.time()),
            )
            self._connect().commit()

    def settle_from_attestation(self, attestation: Attestation, reward_atoms: int) -> RewardRecord:
        if not attestation.quorum_passed:
            raise ValueError("cannot settle rejected attestation")

        # One lock for height and insert: two settlements at once must not both take the same height.
        with self._lock:
            height = self.next_height()
            block_hash = hashlib.sha256(
                f"{height}:{attestation.work_root()}:{attestation.miner_id}".encode()
            ).hexdigest()
            record = RewardRecord(
                height=height,
                job_id=attestation.job_id,
                miner_id=attestation.miner_id,
                atoms=reward_atoms,
                work_root=attestation.work_root(),
                block_hash=block_hash,
            )
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO rewards (height, job_id, miner_id, atoms, work_root, block_hash, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.height,
                    record.job_id,
                    record.miner_id,
                    record.atoms,
                    record.work_root,
                    record.block_hash,
                    record.created_at,
                ),
            )
            conn.execute(
                """
                INSERT INTO balances (miner_id, atoms) VALUES (?, ?)
                ON CONFLICT(miner_id) DO UPDATE SET atoms = atoms + excluded.atoms
                """,
                (record.miner_id, record.atoms),
            )
            conn.execute(
                "UPDATE escrow SET status = ? WHERE job_id = ?",
                ("settled", attestation.job_id),
            )
            conn.commit()
        return record

    def balance(self, miner_id: str) -> int:
        with self._lock:
            row = self._connect().execute(
                "SELECT atoms FROM balances WHERE miner_id = ?", (miner_id,)
            ).fetchone()
            return int(row["atoms"]) if row else 0

    def recent(self, limit: int = 20) -> list[RewardRecord]:
        with self._lock:
            rows = self._connect().execute(
                "SELECT * FROM rewards ORDER BY height DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            RewardRecord(
                height=r["height"],
                job_id=r["job_id"],
                miner_id=r["miner_id"],
                atoms=r["atoms"],
                work_root=r["work_root"],
                block_hash=r["block_hash"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def export_jsonl(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for rec in reversed(self.recent(limit=10_000)):
                f.write(json.dumps(rec.model_dump()) + "\n")
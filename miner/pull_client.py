"""Miner side of pull mode (ROADMAP 1.7): ask the gateway for work, post answers.

Runs one polling loop per batch slot, so a miner with N_PARALLEL=4 has four
jobs in hand at once and the batch engine generates them together. Only
outbound HTTPS: works behind any home router, no port forwarding.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx

from proto.pull_auth import sign_headers
from miner.capacity import build_capacity_offer
from miner.worker import MinerBusyError, MinerWorker, ModelNotServedError
from proto.schemas import InferenceJob


class PullClient:
    def __init__(
        self,
        worker: MinerWorker,
        gateway: str,
        identity,  # shard.transport.NodeIdentity
        slots: int | None = None,
        wait_s: float = 25.0,
        http: Any = None,  # anything with .post(url, content=, headers=, timeout=)
        log=print,
    ) -> None:
        self.worker = worker
        self.gateway = gateway.rstrip("/")
        self.identity = identity
        self.slots = slots or worker.parallel
        self.wait_s = wait_s
        self.http = http or httpx.Client()
        self.log = log
        self.miner_id: str | None = None
        self.jobs_done = 0
        self.jobs_failed = 0
        # For the dashboard: last answer from the gateway, last job, last error.
        self.last_ok_at: float | None = None
        self.last_job_at: float | None = None
        self.last_error: str | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ wire

    def _post(self, path: str, payload: dict, timeout: float) -> Any:
        body = json.dumps(payload).encode()
        return self.http.post(
            self.gateway + path,
            content=body,
            headers=sign_headers(self.identity, path, body),
            timeout=timeout,
        )

    def _offer(self) -> dict:
        w = self.worker
        offer = build_capacity_offer(
            miner_id=w.miner_id, model_id=w.model_id, model_path=w.model_path, backend=w.backend
        )
        offer.payout_address = w.payout_address
        if getattr(w, "identity", None) is not None:
            from proto.sealing import publish_enc_key

            offer.node_pubkey = w.identity.node_id
            offer.enc_pubkey, offer.enc_sig = publish_enc_key(w.identity)
        offer.parallel = self.slots
        offer.max_queue = w.max_queue
        offer.endpoint = ""
        return offer.model_dump()

    # ------------------------------------------------------------ loop

    def poll_once(self) -> bool:
        """One poll; runs the job if one came. Returns True if a job was handled."""
        r = self._post("/v1/miner/poll", {"offer": self._offer(), "wait_s": self.wait_s}, self.wait_s + 15)
        if r.status_code == 204:
            self._note_id(r)
            self._mark_ok()
            return False
        if r.status_code != 200:
            raise RuntimeError(f"poll refused ({r.status_code}): {r.text[:300]}")
        self._note_id(r)
        self._mark_ok()
        job = InferenceJob.model_validate_json(r.content)
        payload: dict[str, Any] = {"job_id": job.job_id}
        try:
            payload["result"] = self.worker.run_job(job).model_dump()
        except (MinerBusyError, ModelNotServedError, RuntimeError, ValueError) as exc:
            payload["error"] = str(exc)[:500]
        r = self._post("/v1/miner/result", payload, 30)
        ok = r.status_code == 200 and "result" in payload
        with self._lock:
            if ok:
                self.jobs_done += 1
                self.last_job_at = time.time()
            else:
                self.jobs_failed += 1
        if r.status_code != 200:
            self.log(f"[miner] gateway refused result for {job.job_id}: {r.status_code} {r.text[:200]}")
        elif "error" in payload:
            self.log(f"[miner] job {job.job_id} failed: {payload['error']}")
        return True

    def _mark_ok(self) -> None:
        self.last_ok_at = time.time()
        self.last_error = None

    def _note_id(self, r) -> None:
        mid = r.headers.get("X-Miner-Id")
        if mid and mid != self.miner_id:
            self.miner_id = mid
            self.log(f"[miner] connected to {self.gateway} as {mid}")

    def run_slot(self, stop: threading.Event) -> None:
        backoff = 2.0
        while not stop.is_set():
            try:
                self.poll_once()
                backoff = 2.0
            except Exception as exc:  # noqa: BLE001 - network blips, gateway restarts
                self.last_error = str(exc)[:300]
                self.log(f"[miner] {exc}; retrying in {backoff:.0f}s")
                stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)

    def run(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        threads = [
            threading.Thread(target=self.run_slot, args=(stop,), name=f"pull-{i}", daemon=True)
            for i in range(self.slots)
        ]
        for t in threads:
            t.start()
            time.sleep(0.2)  # stagger first polls
        last = (-1, -1)
        try:
            while not stop.wait(300):
                now = (self.jobs_done, self.jobs_failed)
                if now != last:
                    self.log(f"[miner] {now[0]} jobs done, {now[1]} failed")
                    last = now
        finally:
            stop.set()
            # Room for a poll in progress to return and a job in hand to finish
            # and be delivered, so stopping (or a dashboard restart) loses no work.
            for t in threads:
                t.join(timeout=self.wait_s + 120)

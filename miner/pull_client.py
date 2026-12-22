"""Miner side of pull mode: ask the gateway for work, post answers.

Runs one polling loop per batch slot, so a miner with N_PARALLEL=4 has four
jobs in hand at once and the batch engine generates them together. Only
outbound HTTPS: works behind any home router, no port forwarding.

While a job runs, the answer so far goes to `/v1/miner/chunk` a few times a
second, so the asker can read it as it is written (docs/latency.md). Only the
final signed result counts: the gateway fails the job if that result doesn't
start with the text streamed.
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

CHUNK_INTERVAL_S = 0.25  # at most this often per job


class _ChunkSender:
    """Posts the growing answer of one job, from its own thread, so a slow
    gateway never holds up generation. A gateway that refuses a chunk (an
    older one without the endpoint, or a job it no longer streams) gets no
    more for this job; the final result goes as usual."""

    def __init__(self, client: "PullClient", job_id: str) -> None:
        self.client, self.job_id = client, job_id
        self._text, self._sent = "", 0
        self._cond = threading.Condition()
        self._closed = self._dead = False
        self._thread = threading.Thread(target=self._loop, name=f"chunks-{job_id[:8]}", daemon=True)
        self._thread.start()

    def __call__(self, text: str) -> None:
        with self._cond:
            self._text = text
            self._cond.notify()

    def close(self) -> None:
        """Send what is left, then stop. Called before the result is posted."""
        with self._cond:
            self._closed = True
            self._cond.notify()
        self._thread.join(timeout=10)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and len(self._text) <= self._sent:
                    self._cond.wait()
                text, closed = self._text, self._closed
            if len(text) > self._sent and not self._dead:
                try:
                    r = self.client._post("/v1/miner/chunk", {"job_id": self.job_id, "offset": self._sent,
                                                              "text": text[self._sent:]}, 10)
                    if r.status_code == 200:
                        self._sent = len(text)
                    else:
                        self._dead = True
                except Exception:  # noqa: BLE001 - a lost chunk only delays the text, never the job
                    self._dead = True
            if closed or self._dead:
                return
            time.sleep(CHUNK_INTERVAL_S)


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
        chunks = _ChunkSender(self, job.job_id) if job.stream else None
        try:
            run = self.worker.run_job(job, on_partial=chunks) if chunks is not None else self.worker.run_job(job)
            payload["result"] = run.model_dump()
        except (MinerBusyError, ModelNotServedError, RuntimeError, ValueError) as exc:
            payload["error"] = str(exc)[:500]
        finally:
            if chunks is not None:
                chunks.close()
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

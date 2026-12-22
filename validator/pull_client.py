"""Validator side of the open pool: judge jobs you were drawn for.

A miner that holds its payout key runs this next to mining. The chain draws
each job's committee from addresses that did useful work recently, so the
key that earns is the key that judges. The loop long-polls every gateway it
knows (outbound only, no open port), judges each task with the same checks
as every validator (validator/judge.py), and sends back a vote signed with
that key. A gateway only hands a validator tasks for jobs the chain drew it
for; the chain rejects votes from anyone else.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx

from proto.schemas import InferenceJob, JobResult
from proto.validator_auth import sign_headers
from validator.judge import JudgeValidator


class ValidatorClient:
    def __init__(self, keypair, gateways: list[str], wait_s: float = 25.0, http: Any = None, log=print,
                 checker=None, embedder=None) -> None:
        self.keypair = keypair
        # checker: the miner's own model, to recompute logits in spot checks;
        # embedder: its embedding model, to recompute embedding answers
        self.judge = JudgeValidator(keypair=keypair, checker=checker, embedder=embedder)
        self.address = self.judge.validator_id
        self.gateways = [g.rstrip("/") for g in gateways if g]
        self.wait_s = wait_s
        self.http = http or httpx.Client()
        self.log = log
        self.votes_sent = 0
        self.last_error: str | None = None

    def _post(self, gateway: str, path: str, payload: dict, timeout: float) -> Any:
        body = json.dumps(payload).encode()
        return self.http.post(gateway + path, content=body,
                              headers=sign_headers(self.keypair, path, body), timeout=timeout)

    def poll_once(self, gateway: str) -> bool:
        """One poll of one gateway; judges the task if one came. True if it voted."""
        r = self._post(gateway, "/v1/validator/poll", {"wait_s": self.wait_s, "enc_key": self.judge.enc_key()},
                       self.wait_s + 15)
        if r.status_code == 204:
            return False
        if r.status_code == 404:
            raise RuntimeError("this gateway has no validator endpoints (older version)")
        if r.status_code != 200:
            raise RuntimeError(f"validator poll refused ({r.status_code}): {r.text[:300]}")
        task = r.json()
        job = InferenceJob.model_validate(task["job"])
        result = JobResult.model_validate(task["result"])
        beneficiary = task.get("audit_beneficiary") or ""
        if task.get("spot"):
            vote = self.judge.spot(job, result, beneficiary, task["spot"])
        elif beneficiary:
            vote = self.judge.audit(job, result, beneficiary)
        else:
            vote = self.judge.evaluate(job, result)
        r = self._post(gateway, "/v1/validator/vote",
                       {"task_id": task["task_id"], "vote": vote.model_dump() if vote is not None else None}, 30)
        if r.status_code == 200:
            self.votes_sent += 1
        else:
            self.log(f"[validator] {gateway} refused vote: {r.status_code} {r.text[:200]}")
        return True

    def run_gateway(self, gateway: str, stop: threading.Event) -> None:
        backoff = 2.0
        while not stop.is_set():
            try:
                self.poll_once(gateway)
                backoff = 2.0
            except Exception as exc:  # noqa: BLE001 - network blips, gateway restarts
                self.last_error = str(exc)[:300]
                stop.wait(backoff)
                backoff = min(backoff * 2, 300.0)

    def start(self, stop: threading.Event) -> list[threading.Thread]:
        threads = [threading.Thread(target=self.run_gateway, args=(g, stop), name=f"validate-{i}", daemon=True)
                   for i, g in enumerate(self.gateways)]
        for t in threads:
            t.start()
            time.sleep(0.1)
        self.log(f"[validator] judging as {self.address} on {len(self.gateways)} gateway(s)")
        return threads

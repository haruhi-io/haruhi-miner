"""Which gateway and chain node the miner's dashboard talks to right now.

Mining pulls from every gateway at once; the page (balance, deposit, Ask,
Send) needs one. `Route.pick` gives the first in the miner's list that
answers, so the page keeps working while another is down. A gateway comes
with its own chain view (<gateway>/chain), unless CHAIN_URL names chain nodes:
then only those are asked. Callers that spend coins pick once and keep that
pair to the end of the operation.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import httpx

PICK_TTL_S = 30.0
PROBE_TIMEOUT_S = 5.0


class Route:
    def __init__(self, gateways: list[str], chains: list[str] | None = None,
                 client_factory: Callable[[float], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.gateways = [g.rstrip("/") for g in gateways]
        self.chains = [c.rstrip("/") for c in chains or []]
        if not self.gateways:
            raise ValueError("no gateway")
        self._client = client_factory or (lambda timeout: httpx.Client(timeout=timeout))
        self._clock = clock
        self._lock = threading.Lock()
        self._picked: tuple[str, str] | None = None
        self._at = 0.0

    @property
    def fallback(self) -> tuple[str, str]:
        """The first of each: used when nothing answers, so the page shows that error."""
        return self.gateways[0], self.chains[0] if self.chains else self.gateways[0] + "/chain"

    def pick(self, fresh: bool = False) -> tuple[str, str]:
        """(gateway, chain URL), checked at most every PICK_TTL_S, or now if `fresh`."""
        if len(self.gateways) == 1 and len(self.chains) <= 1:
            return self.fallback  # no choice to make
        with self._lock:  # one probe at a time; the others use its answer
            if self._picked is None or fresh or self._clock() - self._at >= PICK_TTL_S:
                self._picked = self._probe()
                self._at = self._clock()
            return self._picked

    def _probe(self) -> tuple[str, str]:
        gateway, chain = self.fallback
        with self._client(PROBE_TIMEOUT_S) as c:
            if self.chains:
                gateway = next((g for g in self.gateways if _answers(c, g)), gateway)
                chain = next((u for u in self.chains if _answers(c, u)), chain)
            else:  # through the gateway to its chain: both have to work
                gateway = next((g for g in self.gateways if _answers(c, g + "/chain")), gateway)
                chain = gateway + "/chain"
        return gateway, chain


def _answers(client: Any, base: str) -> bool:
    try:
        r = client.get(f"{base}/health")
        return r.status_code == 200 and isinstance(r.json(), dict)
    except (httpx.HTTPError, ValueError):
        return False

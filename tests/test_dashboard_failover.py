"""The miner dashboard follows whichever gateway answers (miner/route.py)."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

from haruhi_wallet.store import WalletStore
from miner import ask, dashboard
from miner.route import PICK_TTL_S, Route

from test_ask import COIN, GW, CHAIN, Clock, FakeNetwork, FakeResponse

ONE, TWO = "https://one.example", "https://two.example"


class TwoGateways:
    """Two gateways in front of test_ask's fake network. `down` ones refuse, or answer 503 text (our edge)."""

    def __init__(self, net: FakeNetwork) -> None:
        self.net, self.down, self.edge = net, set(), False
        self.calls: list[str] = []

    def __call__(self, timeout: float) -> "TwoGateways":
        return self

    def __enter__(self) -> "TwoGateways":
        return self

    def __exit__(self, *exc) -> None:
        pass

    def _go(self, method: str, url: str, **kw):
        self.calls.append(url)
        host = next(h for h in (ONE, TWO) if url.startswith(h))
        if host in self.down:
            if self.edge:
                return httpx.Response(503, text="temporarily unreachable")
            raise httpx.ConnectError("refused")
        path = url[len(host):]
        if path == "/health":
            return FakeResponse(200, {"status": "ok"})
        if path.startswith("/chain/bond/") and method == "get":
            return httpx.Response(200, json={"bonded_atoms": 0, "bond_required": True},
                                  request=httpx.Request("GET", url))
        if path == "/chain/bond/send":
            return httpx.Response(200, json={})
        url = CHAIN + path[len("/chain"):] if path.startswith("/chain/") else GW + path
        return getattr(self.net, method)(url, **kw)

    def get(self, url, **kw):
        return self._go("get", url, **kw)

    def post(self, url, **kw):
        return self._go("post", url, **kw)

    def to(self, end: str) -> list[str]:
        return [u for u in self.calls if u.endswith(end)]


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        store = WalletStore(self.dir / "wallet.json")
        self.addr = store.create("miner").address
        self.other = WalletStore(self.dir / "other.json").create("m").address
        self.fake = FakeNetwork(self.other)
        self.net = TwoGateways(self.fake)
        self.clock = Clock()
        self.route = Route([ONE, TWO], client_factory=self.net, clock=self.clock)


class RouteTests(_Base):
    def test_first_that_answers_and_back_again(self) -> None:
        self.assertEqual(self.route.pick(), (ONE, ONE + "/chain"))
        self.net.down = {ONE}
        self.assertEqual(self.route.pick()[0], ONE)  # not checked again yet
        self.assertEqual(self.route.pick(fresh=True), (TWO, TWO + "/chain"))
        self.net.down = set()
        self.clock.t += PICK_TTL_S
        self.assertEqual(self.route.pick()[0], ONE)

    def test_an_edge_503_is_not_an_answer(self) -> None:
        self.net.down, self.net.edge = {ONE}, True
        self.assertEqual(self.route.pick()[0], TWO)

    def test_none_answers(self) -> None:
        self.net.down = {ONE, TWO}
        self.assertEqual(self.route.pick(), (ONE, ONE + "/chain"))

    def test_one_gateway_is_never_probed(self) -> None:
        route = Route([ONE], client_factory=self.net)
        self.assertEqual(route.pick(fresh=True), (ONE, ONE + "/chain"))
        self.assertEqual(self.net.calls, [])

    def test_own_chain_nodes_are_the_only_ones_asked(self) -> None:
        self.net.down = {ONE}
        self.assertEqual(Route([ONE, TWO], [ONE + "/chain"], self.net).pick(), (TWO, ONE + "/chain"))
        self.assertEqual(Route([ONE], [ONE + "/chain", TWO + "/chain"], self.net).pick(), (ONE, TWO + "/chain"))


class PageTests(_Base):
    def setUp(self) -> None:
        super().setUp()
        self.svc = ask.AskService(gateway=ONE, chain_url=ONE + "/chain", payout_address=self.addr,
                                  wallet_path=self.dir / "wallet.json", data_dir=self.dir,
                                  client_factory=self.net, clock=self.clock, route=self.route)
        now = time.time()
        self.pulls = [SimpleNamespace(gateway=g, miner_id=m, jobs_done=d, jobs_failed=f, last_ok_at=ok,
                                      last_job_at=job, last_error=e) for g, m, d, f, ok, job, e in
                      ((ONE, None, 2, 1, now - 900, now - 950, "poll refused (503)"), (TWO, "m-x", 5, 0, now, now - 9, None))]
        self.state = dashboard.MinerState(
            worker=SimpleNamespace(miner_id="m-x", model_id="t", backend="llama", n_threads=4, parallel=4),
            pull=dashboard.AllPulls(self.pulls), gateway=f"{ONE}, {TWO}", chain_url=ONE + "/chain",
            payout_address=self.addr, data_dir=self.dir, wallet_path=self.dir / "wallet.json",
            machine_ram_gb=32.0, http=self.net, route=self.route)

    def quote(self):
        return self.svc.quote({"prompt": "What is PoUW?", "model": "pouw-cpu-8b", "max_tokens": 250})

    def test_status_counts_every_gateway(self) -> None:
        st = self.state.status()
        self.assertTrue(st["connected"])
        self.assertEqual((st["jobs_done"], st["jobs_failed"], st["miner_id"]), (7, 1, "m-x"))
        self.assertLess(st["last_job_age_s"], 60)
        self.assertEqual(st["gateway"], f"{ONE} (not answering), {TWO}")
        self.pulls[0].last_error = None  # a long job, not a failure
        self.assertEqual(self.state.status()["gateway"], f"{ONE}, {TWO}")
        self.pulls[0].last_error = "poll refused (503)"
        self.pulls[1].last_ok_at = None
        st = self.state.status()
        self.assertFalse(st["connected"])
        self.assertEqual(st["last_error"], "poll refused (503)")

    def test_balance_and_deposit_with_the_first_down(self) -> None:
        self.net.down = {ONE}
        self.assertIsNone(self.state.balance()["error"])
        self.assertIsNone(self.state.deposit()["error"])
        self.state.change_deposit({"kind": "bond", "coins": 1})
        self.assertEqual(self.net.to("/bond/send"), [TWO + "/chain/bond/send"])

    def test_ask_with_the_first_down(self) -> None:
        self.assertTrue(self.svc.status()["models"])
        self.net.down = {ONE}  # goes down between the page load and the question
        entry = self.svc.pay({"job_id": self.quote()["job_id"]})
        self.assertEqual(entry["answer"], "Useful work, not hashing.")
        self.assertEqual({u[:len(TWO)] for u in self.net.to("/run")}, {TWO})

    def test_a_quote_is_paid_where_it_was_made(self) -> None:
        q = self.quote()
        self.net.down = {ONE}
        self.route.pick(fresh=True)  # the page has moved on
        with self.assertRaises(ask.AskError):
            self.svc.pay({"job_id": q["job_id"]})
        self.assertEqual({u[:len(ONE)] for u in self.net.to("/run")}, {ONE})
        self.assertEqual(self.fake.ran, [])

    def test_send_with_the_first_down(self) -> None:
        self.net.down = {ONE}
        fee = self.svc.send_check({"to": self.other, "coins": "1"})["fee_atoms"]
        self.svc.send({"to": self.other, "atoms": COIN, "fee_atoms": fee})
        self.assertEqual(self.net.to("/tx/send"), [TWO + "/chain/tx/send"])


if __name__ == "__main__":
    unittest.main()

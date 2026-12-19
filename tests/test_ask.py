"""Ask page: spend the miner's payout wallet on a model (miner/ask.py)."""

from __future__ import annotations

import http.client
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from miner import ask, dashboard
from proto.schemas import InferenceJob
from wallet.store import WalletStore

GW = "https://gw.example"
CHAIN = "https://gw.example/chain"
COIN = 100_000_000


class FakeResponse:
    def __init__(self, status: int, body) -> None:
        self.status_code, self._body = status, body

    def json(self):
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeNetwork:
    """A gateway and chain node that build real jobs, so the wallet's checks run for real."""

    def __init__(self, miner_address: str, price_atoms: int = 30 * COIN) -> None:
        self.miner_address = miner_address
        self.price = price_atoms
        self.tamper: str | None = None      # "prompt": the gateway swaps the prompt
        self.run_fails = False
        self.run_status = 422
        self.run_message = "validators rejected the answer; nothing was spent"
        self.prepare_error: tuple[int, dict] | None = None
        self.tokens = 6
        self.offers = [{"payout_address": miner_address, "models": [{"model_id": "pouw-cpu-8b"}]}]
        self.jobs: dict[str, dict] = {}
        self.ran: list[dict] = []
        self.terms_version = ""             # set: the gateway requires its terms
        self.prepared_with: list[dict] = []
        self.balance_atoms = 1234 * COIN + 5 * COIN // 10

    def __call__(self, timeout: float):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        pass

    def get(self, url: str, params=None, headers=None):
        if url == f"{GW}/v1/models":
            return FakeResponse(200, {"default_model": "pouw-cpu-8b", "data": [
                {"id": "pouw-auto", "pouw": {"available": True}},
                # As the gateway reports it: the floor per 1k tokens times the work weight.
                {"id": "pouw-cpu-8b", "pouw": {"available": True, "work_weight": 3,
                                               "min_price_atoms_per_1k_tokens": 300 * COIN}},
                {"id": "gpt-oss-120b", "pouw": {"available": False, "work_weight": 11,
                                                "min_price_atoms_per_1k_tokens": 100 * COIN}},
                {"id": "tinyllama-1.1b-q4", "pouw": {"available": True, "work_weight": 1,
                                                     "min_price_atoms_per_1k_tokens": 100 * COIN}},
            ]})
        if url == f"{GW}/v1/capacity":
            return FakeResponse(200, {"offers": self.offers})
        if url.startswith(f"{CHAIN}/wallet/balance/"):
            return FakeResponse(200, {"atoms": self.balance_atoms})
        if url == f"{CHAIN}/health":
            return FakeResponse(200, {"height": 500})
        if url == f"{GW}/v1/terms":
            return FakeResponse(200, self.terms())
        raise AssertionError(f"unexpected GET {url}")

    def terms(self) -> dict:
        return {"required": bool(self.terms_version), "version": self.terms_version or None,
                "terms_url": "https://haruhi.io/terms", "privacy_url": "https://haruhi.io/abuse",
                "risk_url": "https://haruhi.io/risk", "accept_field": "accept_terms"}

    def post(self, url: str, json=None):
        if url == f"{GW}/v1/jobs":
            self.prepared_with.append(json)
            if self.prepare_error:
                return FakeResponse(*self.prepare_error)
            if self.terms_version and json.get("accept_terms") != self.terms_version:
                return FakeResponse(428, {"detail": {"error": "terms_not_accepted", "message": "accept",
                                                     **self.terms()}})
            from proto.schemas import ChatMessage, prompt_from_messages

            prompt = prompt_from_messages([ChatMessage(**m) for m in json["messages"]])
            if self.tamper == "prompt":
                prompt = "something else"
            job = InferenceJob(job_id=json["job_id"], model_id=json["model"], prompt=prompt,
                               temperature=json["temperature"], max_tokens=json["max_tokens"],
                               seed_height=json["seed_height"], sample_seed=7)
            c = job.commitment()
            half = self.price // 2
            out = {
                "job_id": job.job_id, "miner_id": "m-1234567890abcdef", "job_commitment": c,
                "job": {"job_id": job.job_id, "model_id": job.model_id, "prompt": prompt,
                        "temperature": job.temperature, "max_tokens": job.max_tokens,
                        "seed_height": job.seed_height, "sample_seed": 7},
                "payment": {"from_address": json["payer_address"], "to_address": self.miner_address,
                            "atoms": half, "fee_atoms": self.price - half, "nonce": 0,
                            "job_commitment": c},
                "price": {"total_atoms": self.price, "to_miner_atoms": half,
                          "burn_atoms": self.price - half},
            }
            self.jobs[job.job_id] = out
            return FakeResponse(200, out)
        if url.startswith(f"{GW}/v1/jobs/") and url.endswith("/run"):
            if self.run_fails:
                return FakeResponse(self.run_status, {"detail": self.run_message})
            self.ran.append(json["payment"])
            return FakeResponse(200, {
                "choices": [{"message": {"role": "assistant", "content": "Useful work, not hashing."}}],
                "usage": {"completion_tokens": self.tokens},
                "pouw": {"miner_id": "m-1234567890abcdef", "charged_atoms": self.price,
                         "payment_txid": json["payment"]["txid"]},
            })
        raise AssertionError(f"unexpected POST {url}")


class Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


class AskServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        store = WalletStore(self.dir / "wallet.json")
        store.init_seed()
        self.addr = store.create("miner").address
        miner = WalletStore(self.dir / "other.json")
        miner.init_seed()
        self.net = FakeNetwork(miner.create("m").address)
        self.clock = Clock()
        self.svc = ask.AskService(gateway=GW, chain_url=CHAIN, payout_address=self.addr,
                                  wallet_path=self.dir / "wallet.json", data_dir=self.dir,
                                  client_factory=self.net, clock=self.clock)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def quote(self, **kw):
        return self.svc.quote({"prompt": "What is PoUW?", "model": "pouw-cpu-8b", "max_tokens": 250, **kw})

    def test_status_lists_only_live_models_with_estimates(self) -> None:
        st = self.svc.status()
        self.assertTrue(st["enabled"])
        self.assertEqual([m["id"] for m in st["models"]], ["pouw-cpu-8b", "tinyllama-1.1b-q4"])
        # 300 HRH per 1k tokens (weight already in) x 250 tokens; not multiplied by the weight again
        self.assertAlmostEqual(st["models"][0]["estimate"]["250"], 75.0)
        self.assertEqual(st["limits"], ask.DEFAULT_LIMITS)

    def test_quote_then_pay_signs_exactly_the_quoted_job(self) -> None:
        q = self.quote()
        self.assertAlmostEqual(q["total"], 30.0)
        self.assertEqual(self.net.ran, [])  # nothing signed or sent at the quote
        entry = self.svc.pay({"job_id": q["job_id"]})
        self.assertEqual(entry["answer"], "Useful work, not hashing.")
        self.assertAlmostEqual(entry["paid"], 30.0)
        sent = self.net.ran[0]
        self.assertEqual(sent["from_address"], self.addr)
        self.assertEqual(sent["job_commitment"], self.net.jobs[q["job_id"]]["job_commitment"])
        self.assertTrue(sent["signature_hex"])
        self.assertFalse(entry["verified"])  # the fake carries no signed proof, and the page says so
        self.assertEqual(self.svc.spent_24h_atoms(), 30 * COIN)
        self.assertEqual(self.svc.status()["history"][0]["prompt"], "What is PoUW?")
        with self.assertRaises(ask.AskError):  # a quote pays once
            self.svc.pay({"job_id": q["job_id"]})

    def test_tampered_job_is_not_signed(self) -> None:
        self.net.tamper = "prompt"
        with self.assertRaises(ask.AskError) as cm:
            self.quote()
        self.assertIn("prompt", str(cm.exception))
        self.assertEqual(self.net.ran, [])

    def test_per_question_limit(self) -> None:
        ask.save_limits(self.dir, {"max_per_question": 20.0})
        with self.assertRaises(ask.AskError) as cm:
            self.quote()
        self.assertIn("limit", str(cm.exception))

    def test_over_the_limit_reads_in_hrh_with_the_balance(self) -> None:
        # As the gateway refuses a job over the budget the page sent.
        self.net.prepare_error = (402, {"detail": {"error": "over_budget", "message":
                                  "the cheapest live quote for 'pouw-cpu-8b' is 440.92086 HRH; your budget is 100 HRH"}})
        with self.assertRaises(ask.AskError) as cm:
            self.quote()
        self.assertEqual(str(cm.exception),
                         "The payment couldn't go through: the cheapest live quote for 'pouw-cpu-8b' is "
                         "440.92086 HRH; your budget is 100 HRH. Your wallet holds 1,234.5 HRH. Your limits: "
                         "100 HRH per question, 500 HRH left for today. Raise them under Spending limits, "
                         "or pick a shorter answer or a smaller model.")
        # Short of coins: the balance, and no advice about limits.
        self.net.balance_atoms = 12 * COIN
        self.net.prepare_error = (402, {"detail": {"error": "insufficient_funds", "message":
                                  "haruhi1x can spend 12 HRH; this request costs 30 HRH"}})
        with self.assertRaises(ask.AskError) as cm:
            self.quote()
        self.assertEqual(str(cm.exception), "The payment couldn't go through: haruhi1x can spend 12 HRH; "
                                            "this request costs 30 HRH. Your wallet holds 12 HRH.")

    def test_daily_limit_counts_past_spending_and_rolls_over(self) -> None:
        ask.save_limits(self.dir, {"max_per_day": 50.0})
        self.svc.pay({"job_id": self.quote()["job_id"]})       # 30 spent, 20 left: under the 30 price
        with self.assertRaises(ask.AskError):
            self.quote()
        self.clock.t += 86400 + 1                               # a day later the 30 no longer counts
        self.assertEqual(self.svc.spent_24h_atoms(), 0)
        self.assertAlmostEqual(self.quote()["total"], 30.0)

    def test_limit_lowered_after_the_quote_blocks_payment(self) -> None:
        q = self.quote()
        ask.save_limits(self.dir, {"max_per_question": 10.0})
        with self.assertRaises(ask.AskError):
            self.svc.pay({"job_id": q["job_id"]})
        self.assertEqual(self.net.ran, [])

    def test_expired_or_cancelled_quotes_do_not_pay(self) -> None:
        q = self.quote()
        self.clock.t += ask.QUOTE_TTL_S + 1
        with self.assertRaises(ask.AskError) as cm:
            self.svc.pay({"job_id": q["job_id"]})
        self.assertIn("expired", str(cm.exception))
        q = self.quote()
        self.svc.cancel()
        with self.assertRaises(ask.AskError):
            self.svc.pay({"job_id": q["job_id"]})
        with self.assertRaises(ask.AskError):
            self.svc.pay({"job_id": "not-a-quote"})
        self.assertEqual(self.net.ran, [])

    def test_failed_job_charges_nothing_and_frees_the_wallet(self) -> None:
        self.net.run_fails = True
        with self.assertRaises(ask.AskError) as cm:
            self.svc.pay({"job_id": self.quote()["job_id"]})
        self.assertIn("validators rejected the answer, so you weren't charged", str(cm.exception))
        self.assertNotIn("422", str(cm.exception))
        self.assertEqual(self.svc.spent_24h_atoms(), 0)
        self.assertFalse(self.svc.status()["busy"])

    def test_model_only_this_miner_serves_is_flagged_and_refused(self) -> None:
        self.net.offers.append({"payout_address": self.addr, "models": [{"model_id": "tinyllama-1.1b-q4"}]})
        flags = {m["id"]: m["self_only"] for m in self.svc.status()["models"]}
        self.assertEqual(flags, {"pouw-cpu-8b": False, "tinyllama-1.1b-q4": True})
        with self.assertRaises(ask.AskError) as cm:
            self.quote(model="tinyllama-1.1b-q4")
        self.assertIn("can't pay itself", str(cm.exception))
        self.assertEqual(self.net.jobs, {})  # refused before asking the gateway

    def test_gateway_self_payment_refusal_reads_plainly(self) -> None:
        self.net.prepare_error = (409, {"detail": "the chosen miner pays out to your own address; "
                                                  "the chain refuses a transfer to yourself"})
        with self.assertRaises(ask.AskError) as cm:
            self.quote()
        self.assertEqual(str(cm.exception), ask.SELF_ONLY)

    def test_busy_network_and_unknown_errors_read_plainly(self) -> None:
        self.net.run_fails, self.net.run_status = True, 503
        self.net.run_message = {"error": "miner_busy", "message": "miner queue full; refunded, retry shortly"}
        with self.assertRaises(ask.AskError) as cm:
            self.svc.pay({"job_id": self.quote()["job_id"]})
        self.assertEqual(str(cm.exception), "The network is busy right now (miner queue full). "
                                            "Try again in a minute. You weren't charged.")
        self.net.prepare_error = (400, {"detail": "prompt too long for this model"})
        with self.assertRaises(ask.AskError) as cm:
            self.quote()
        self.assertEqual(str(cm.exception), "The gateway refused (400): prompt too long for this model.")

    def test_answer_at_the_length_limit_is_flagged(self) -> None:
        self.net.tokens = 100
        self.assertTrue(self.svc.pay({"job_id": self.quote(max_tokens=100)["job_id"]})["cut_off"])
        self.net.tokens = 40
        self.assertFalse(self.svc.pay({"job_id": self.quote(max_tokens=100)["job_id"]})["cut_off"])

    def test_bad_input(self) -> None:
        for kw in ({"prompt": ""}, {"prompt": "x" * (ask.MAX_PROMPT_CHARS + 1)}, {"max_tokens": 7},
                   {"model": "gpt-oss-120b"}, {"model": "pouw-mock"}):
            with self.assertRaises(ask.AskError):
                self.quote(**kw)
        for bad in ({"max_per_day": -1}, {"max_per_question": "lots"}, {}, []):
            with self.assertRaises((ValueError, TypeError)):
                ask.validate_limits(bad)

    def test_disabled_without_the_payout_key(self) -> None:
        svc = ask.AskService(gateway=GW, chain_url=CHAIN, payout_address=self.addr, wallet_path=None,
                             data_dir=self.dir, client_factory=self.net, clock=self.clock)
        self.assertFalse(svc.status()["enabled"])
        with self.assertRaises(ask.AskError):
            svc.quote({"prompt": "hi", "model": "pouw-cpu-8b", "max_tokens": 250})

    def test_spend_log_holds_amounts_not_text(self) -> None:
        self.svc.pay({"job_id": self.quote()["job_id"]})
        raw = (self.dir / ask.SPEND_FILE).read_text()
        self.assertNotIn("PoUW", raw)
        self.assertNotIn("hashing", raw)


class AskHTTPTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        store = WalletStore(self.dir / "wallet.json")
        store.init_seed()
        self.addr = store.create("miner").address
        other = WalletStore(self.dir / "other.json")
        other.init_seed()
        self.net = FakeNetwork(other.create("m").address)
        pull = SimpleNamespace(miner_id="m-abc", jobs_done=0, jobs_failed=0, last_ok_at=None,
                               last_job_at=None, last_error=None)
        worker = SimpleNamespace(miner_id="m-abc", model_id="tinyllama-1.1b-q4", backend="llama",
                                 n_threads=4, parallel=4)
        http = SimpleNamespace(get=lambda url, headers=None: FakeResponse(200, {"atoms": 0}))
        self.state = dashboard.MinerState(
            worker=worker, pull=pull, gateway=GW, chain_url=CHAIN, payout_address=self.addr,
            data_dir=self.dir, wallet_path=self.dir / "wallet.json", machine_ram_gb=32.0, http=http)
        self.server = dashboard.start(self.state, "127.0.0.1", 0, restart=lambda: None)
        self.port = self.server.server_address[1]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def req(self, method: str, path: str, body=None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = {"Host": f"127.0.0.1:{self.port}"}
        if body is not None:
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, json.loads(data) if data.startswith(b"{") else data

    def test_off_without_service(self) -> None:
        self.assertEqual(self.req("GET", "/api/ask")[0], 404)
        self.assertEqual(self.req("POST", "/api/ask/quote", {})[0], 404)

    def test_round_trip_and_cross_site_refused(self) -> None:
        self.state.ask = ask.AskService(gateway=GW, chain_url=CHAIN, payout_address=self.addr,
                                        wallet_path=self.dir / "wallet.json", data_dir=self.dir,
                                        client_factory=self.net)
        code, st = self.req("GET", "/api/ask")
        self.assertEqual(code, 200)
        self.assertEqual(st["models"][0]["id"], "pouw-cpu-8b")
        body = {"prompt": "hi", "model": "pouw-cpu-8b", "max_tokens": 100}
        evil = {"Origin": "https://evil.example"}
        self.assertEqual(self.req("POST", "/api/ask/quote", body, headers=evil)[0], 403)
        code, q = self.req("POST", "/api/ask/quote", body)
        self.assertEqual(code, 200, q)
        self.assertEqual(self.req("POST", "/api/ask/pay", {"job_id": q["job_id"]}, headers=evil)[0], 403)
        self.assertEqual(self.net.ran, [])
        code, entry = self.req("POST", "/api/ask/pay", {"job_id": q["job_id"]})
        self.assertEqual(code, 200, entry)
        self.assertEqual(entry["answer"], "Useful work, not hashing.")
        code, err = self.req("POST", "/api/ask/quote", {**body, "model": "nope"})
        self.assertEqual(code, 400)
        self.assertIn("served", err["error"])
        code, lim = self.req("POST", "/api/ask/limits", {"max_per_day": 5})
        self.assertEqual((code, lim["limits"]["max_per_day"]), (200, 5.0))
        self.assertEqual(self.req("POST", "/api/ask/limits", {"max_per_day": -5})[0], 400)


if __name__ == "__main__":
    unittest.main()

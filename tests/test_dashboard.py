"""Local miner dashboard (ROADMAP 1.9)."""

from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from miner import dashboard
from wallet.store import WalletStore


class FakeBalanceHTTP:
    def __init__(self, atoms: int = 250_000_000, fail: bool = False) -> None:
        self.atoms, self.fail, self.calls = atoms, fail, 0
        self.summary: dict | None = None
        self.summary_headers: dict | None = None

    def get(self, url: str, headers: dict | None = None):
        if url.endswith("/api/summary"):
            self.summary_headers = headers
            if self.summary is None:
                raise ConnectionError("tracker down")
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.summary)
        self.calls += 1
        if self.fail:
            raise ConnectionError("down")
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"atoms": self.atoms})


class SettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_validate_bounds(self) -> None:
        ok = dashboard.validate_settings({"n_threads": 8, "n_parallel": 2, "ram_gb": 12.34}, 16, 32.0)
        self.assertEqual(ok, {"n_threads": 8, "n_parallel": 2, "ram_gb": 12.3})
        for bad in ({"n_threads": 0}, {"n_threads": 17}, {"n_parallel": 99}, {"ram_gb": 64},
                    {}, [], {"n_threads": "lots"}):
            with self.assertRaises((ValueError, TypeError)):
                dashboard.validate_settings(bad, 16, 32.0)

    def test_save_merges_and_apply_sets_env(self) -> None:
        dashboard.save_settings(self.dir, {"n_threads": 6})
        dashboard.save_settings(self.dir, {"ram_gb": 10.0})
        env = {"N_THREADS": "24"}
        saved = dashboard.apply_settings(self.dir, env)
        self.assertEqual(saved, {"n_threads": 6, "ram_gb": 10.0})
        self.assertEqual(env, {"N_THREADS": "6", "MINER_RAM_GB": "10.0"})  # saved wins over env

    def test_missing_or_broken_file_is_empty(self) -> None:
        self.assertEqual(dashboard.load_settings(self.dir), {})
        (self.dir / dashboard.SETTINGS_FILE).write_text("{not json")
        self.assertEqual(dashboard.apply_settings(self.dir, {}), {})


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        store = WalletStore(self.dir / "wallet.json")
        self.addr = store.create("miner").address
        self.seed = WalletStore(self.dir / "wallet.json").mnemonic
        self.pull = SimpleNamespace(miner_id="m-abc", jobs_done=3, jobs_failed=1,
                                    last_ok_at=time.time(), last_job_at=time.time() - 5,
                                    last_error=None)
        self.worker = SimpleNamespace(miner_id="m-abc", model_id="tinyllama-1.1b-q4",
                                      backend="llama", n_threads=4, parallel=4)
        self.http = FakeBalanceHTTP()
        self.state = dashboard.MinerState(
            worker=self.worker, pull=self.pull, gateway="https://gw.example",
            chain_url="https://gw.example/chain", payout_address=self.addr, data_dir=self.dir,
            wallet_path=self.dir / "wallet.json", machine_ram_gb=32.0, http=self.http)
        self.restarted = threading.Event()
        self.server = dashboard.start(self.state, "127.0.0.1", 0, restart=self.restarted.set)
        self.port = self.server.server_address[1]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def req(self, method: str, path: str, body: dict | None = None, host: str | None = None,
            headers: dict | None = None) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = {"Host": host or f"127.0.0.1:{self.port}"}
        if body is not None:
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data

    def test_page_and_status(self) -> None:
        code, page = self.req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn(b"Haruhi miner", page)
        code, raw = self.req("GET", "/api/status", host=f"localhost:{self.port}")
        s = json.loads(raw)
        self.assertEqual(code, 200)
        self.assertTrue(s["connected"])
        self.assertEqual((s["jobs_done"], s["jobs_failed"]), (3, 1))
        self.assertEqual(s["balance"]["coins"], 2.5)
        self.assertEqual(s["payout_address"], self.addr)
        self.assertTrue(s["has_seed"])
        self.assertNotIn(self.seed, raw.decode())  # the seed is never in status
        self.assertIn(b'id="xlink"', page)
        self.assertEqual(s["explorer_url"], dashboard.explorer_link(self.addr))

    def test_explorer_link(self) -> None:
        base = "https://haruhi.io/explorer"
        self.assertEqual(dashboard.explorer_link("testhrh1abc", base), base + "/testnet/address/testhrh1abc")
        self.assertEqual(dashboard.explorer_link("HARUHI1ABC", base + "/"), base + "/mainnet/address/haruhi1abc")
        self.assertIsNone(dashboard.explorer_link("bc1qabc", base))
        self.assertIsNone(dashboard.explorer_link("testhrh1abc", "off"))
        self.assertIsNone(dashboard.explorer_link("testhrh1abc", "javascript:alert(1)"))

    def test_balance_is_cached_and_survives_errors(self) -> None:
        self.req("GET", "/api/status")
        self.req("GET", "/api/status")
        self.assertEqual(self.http.calls, 1)
        self.http.fail = True
        self.state._balance_at = 0
        s = json.loads(self.req("GET", "/api/status")[1])
        self.assertEqual(s["balance"]["coins"], 2.5)  # last good value kept
        self.assertIn("unavailable", s["balance"]["error"])

    def test_not_connected_after_silence(self) -> None:
        self.pull.last_ok_at = time.time() - 600
        self.pull.last_error = "poll refused (503)"
        s = json.loads(self.req("GET", "/api/status")[1])
        self.assertFalse(s["connected"])
        self.assertEqual(s["last_error"], "poll refused (503)")

    def test_rebinding_host_is_refused(self) -> None:
        self.assertEqual(self.req("GET", "/api/status", host="evil.example:8765")[0], 403)
        self.assertEqual(self.req("POST", "/api/seed", {}, host="evil.example")[0], 403)

    def test_cross_site_posts_are_refused(self) -> None:
        evil = {"Origin": "https://evil.example"}
        self.assertEqual(self.req("POST", "/api/seed", {}, headers=evil)[0], 403)
        # A plain form post (no JSON content type) is refused even without Origin.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("POST", "/api/restart", body="x=1",
                     headers={"Host": f"127.0.0.1:{self.port}",
                              "Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(conn.getresponse().status, 403)
        conn.close()
        self.assertFalse(self.restarted.is_set())

    def test_seed_from_own_origin(self) -> None:
        own = {"Origin": f"http://127.0.0.1:{self.port}"}
        code, raw = self.req("POST", "/api/seed", {}, headers=own)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["seed"], self.seed)

    def test_no_seed_for_external_address(self) -> None:
        self.state.wallet_path = None
        self.assertEqual(self.req("POST", "/api/seed", {})[0], 404)
        self.assertFalse(json.loads(self.req("GET", "/api/status")[1])["has_seed"])

    def test_settings_saved_and_flag_restart(self) -> None:
        code, raw = self.req("POST", "/api/settings", {"n_threads": 2})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["saved"], {"n_threads": 2})
        s = json.loads(self.req("GET", "/api/status")[1])
        self.assertTrue(s["restart_needed"])
        self.assertEqual(self.req("POST", "/api/settings", {"n_threads": 999})[0], 400)

    def test_no_frontier_card_for_ordinary_miners(self) -> None:
        s = json.loads(self.req("GET", "/api/status")[1])
        self.assertIsNone(s["frontier"])

    def test_frontier_card_on_the_frontier_box(self) -> None:
        self.state.frontier_url = "http://tracker:8770"
        self.http.summary = {"verdict": "needed", "signals": [], "manual_done": 0,
                             "manual_total": 13, "drills_passed": [], "polled_at": 1}
        f = json.loads(self.req("GET", "/api/status")[1])["frontier"]
        self.assertEqual(f["verdict"], "needed")
        self.assertTrue(f["reachable"])
        self.assertEqual(f["link"], "http://127.0.0.1:8770")
        self.assertEqual(self.http.summary_headers, {"Host": "127.0.0.1"})  # passes the tracker's guard

    def test_frontier_tracker_down_is_shown_not_fatal(self) -> None:
        self.state.frontier_url = "http://tracker:8770"
        code, raw = self.req("GET", "/api/status")
        self.assertEqual(code, 200)
        f = json.loads(raw)["frontier"]
        self.assertFalse(f["reachable"])
        self.assertIn("unavailable", f["error"])

    def test_restart(self) -> None:
        self.assertEqual(self.req("POST", "/api/restart", {})[0], 200)
        self.assertTrue(self.restarted.wait(3))

    def test_stop_then_start(self) -> None:
        self.addCleanup(os.environ.pop, dashboard.STOPPED_ENV, None)
        self.assertFalse(json.loads(self.req("GET", "/api/status")[1])["stopped"])
        self.assertEqual(self.req("POST", "/api/start", {})[0], 409)  # already mining
        self.assertEqual(self.req("POST", "/api/stop", {})[0], 200)
        self.assertTrue(self.restarted.wait(3))  # drains, then restarts stopped
        self.assertTrue((self.dir / dashboard.STOPPED_FILE).is_file())
        self.assertEqual(os.environ.get(dashboard.STOPPED_ENV), "1")
        # The restarted process: stopped, page up, and Start clears the stop.
        self.restarted.clear()
        self.state.stopped = True
        self.worker.checks_pending = lambda: 2
        s = json.loads(self.req("GET", "/api/status")[1])
        self.assertTrue(s["stopped"])
        self.assertEqual(s["checks_pending"], 2)
        self.assertEqual(self.req("POST", "/api/stop", {})[0], 409)
        self.assertEqual(self.req("POST", "/api/start", {})[0], 200)
        self.assertTrue(self.restarted.wait(3))
        self.assertFalse((self.dir / dashboard.STOPPED_FILE).exists())
        self.assertNotIn(dashboard.STOPPED_ENV, os.environ)

    def test_stop_needs_own_origin(self) -> None:
        evil = {"Origin": "https://evil.example"}
        self.assertEqual(self.req("POST", "/api/stop", {}, headers=evil)[0], 403)
        self.assertFalse((self.dir / dashboard.STOPPED_FILE).exists())

    def test_stop_survives_restarts_but_not_a_start_by_hand(self) -> None:
        self.assertFalse(dashboard.stopped_requested(self.dir, {}, interactive=False))
        self.assertTrue(dashboard.stopped_requested(self.dir, {dashboard.STOPPED_ENV: "1"}, interactive=True))
        (self.dir / dashboard.STOPPED_FILE).write_text("x")
        self.assertTrue(dashboard.stopped_requested(self.dir, {}, interactive=False))  # Docker, reboot
        self.assertTrue((self.dir / dashboard.STOPPED_FILE).exists())
        self.assertFalse(dashboard.stopped_requested(self.dir, {}, interactive=True))  # typed in a terminal
        self.assertFalse((self.dir / dashboard.STOPPED_FILE).exists())


if __name__ == "__main__":
    unittest.main()

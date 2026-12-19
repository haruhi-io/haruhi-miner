"""Local miner dashboard (ROADMAP 1.9).

A small page on http://127.0.0.1:8765 that shows what the miner is doing
(connection, model, jobs, coins earned, payout address), reveals the wallet's
seed phrase for backup, and lets you change the model, threads, batch slots
and the RAM offered to the market. Settings are saved to DATA_DIR/settings.json and
applied on restart (the page has a restart button).

Model picker: lists the registry models with a pinned download and marks the
ones whose RAM floor (min_ram_gb) is above the RAM offered; those can't be
picked. The new model downloads and is hash-checked on restart. If that
fails, the launcher drops the pick and goes back to MODEL_ID, so a bad pick
never leaves the miner unable to start. With MODEL_PATH set (your own GGUF)
the picker is off.

Stop mining: the miner finishes the jobs in hand and starts again stopped:
no model loaded, no jobs taken, the page still up with a Start button, and
spot-check reveals for earlier jobs still posted (a missed reveal costs the
job's pay and part of the deposit). The stop is kept in DATA_DIR/stopped, so
a Docker restart or a reboot doesn't quietly start mining again; starting
the miner by hand from a terminal clears it.

Standard library only. Becomes the UI of the desktop miner (ROADMAP 1.10).

Safety: it binds to 127.0.0.1 by default (the Docker image binds 0.0.0.0
inside the container; publish it as -p 127.0.0.1:8765:8765). Every request
must carry a localhost Host header, which defeats DNS rebinding, and every
POST must be JSON from this page's own origin, which defeats cross-site
requests from other pages open in your browser.

Env: DASHBOARD=0 turns it off; DASHBOARD_HOST, DASHBOARD_PORT (default 8765);
CHAIN_URL (default GATEWAY_URL + /chain) for the balance; EXPLORER_URL
(default https://haruhi.io/explorer, "off" hides the link) for the block
explorer page of the payout address.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import httpx

SETTINGS_FILE = "settings.json"
STOPPED_FILE = "stopped"  # present: mining was stopped from the page
STOPPED_ENV = "MINER_STOPPED"  # set across the restart that a stop does
# settings.json key -> environment variable the worker and capacity code read.
SETTINGS_ENV = {"n_threads": "N_THREADS", "n_parallel": "N_PARALLEL", "ram_gb": "MINER_RAM_GB"}
# Saved but not copied into the environment: the launcher reads it itself.
SETTINGS_KEYS = (*SETTINGS_ENV, "model_id")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
ATOMS_PER_COIN = 100_000_000


# ------------------------------------------------------------------ settings

def load_settings(data_dir: Path) -> dict[str, Any]:
    try:
        raw = json.loads((data_dir / SETTINGS_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: raw[k] for k in SETTINGS_KEYS if k in raw}


def apply_settings(data_dir: Path, environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Copy saved dashboard settings into the environment before the worker
    starts. Saved settings win over env defaults: they are what the user chose
    last, on the page."""
    env = os.environ if environ is None else environ
    saved = load_settings(data_dir)
    for key, value in saved.items():
        if key in SETTINGS_ENV:
            env[SETTINGS_ENV[key]] = str(value)
    return saved


def forget_setting(data_dir: Path, key: str) -> None:
    """Drop one saved setting (the launcher does this when a picked model fails)."""
    saved = load_settings(data_dir)
    if saved.pop(key, None) is None:
        return
    path = data_dir / SETTINGS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved, indent=2), "utf-8")
    tmp.replace(path)


def model_choices(registry: Path | None = None) -> list[dict[str, Any]]:
    """Registry models a miner can pick: those with a pinned download and hash."""
    if registry is None:
        from miner.launch import REGISTRY as registry
    try:
        models = json.loads(Path(registry).read_text("utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        return []
    out = []
    for m in models:
        dl = m.get("download") or {}
        if not dl.get("file") or not m.get("gguf_sha256"):
            continue
        out.append({
            "model_id": m["model_id"],
            "description": m.get("description", ""),
            "min_ram_gb": float(m.get("min_ram_gb") or 0),
            "download_gb": round(dl["size_bytes"] / 1e9, 1) if dl.get("size_bytes") else None,
            "work_weight": m.get("work_weight", 1),
        })
    return out


def validate_settings(body: Any, cpu_count: int, machine_ram_gb: float | None,
                      choices: list[dict[str, Any]] | None = None,
                      offered_ram_gb: float | None = None,
                      current_model_id: str | None = None) -> dict[str, Any]:
    """Check settings from the page. The model (picked now, or else the one
    picked or running, `current_model_id`) must fit in the RAM offered: the
    new `ram_gb` if one is sent, else `offered_ram_gb`."""
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    out: dict[str, Any] = {}
    if "n_threads" in body:
        n = int(body["n_threads"])
        if not 1 <= n <= max(1, cpu_count):
            raise ValueError(f"threads must be 1..{cpu_count}")
        out["n_threads"] = n
    if "n_parallel" in body:
        n = int(body["n_parallel"])
        if not 1 <= n <= 16:
            raise ValueError("batch slots must be 1..16")
        out["n_parallel"] = n
    if "ram_gb" in body:
        gb = round(float(body["ram_gb"]), 1)
        top = machine_ram_gb or 1024.0
        if not 1 <= gb <= top:
            raise ValueError(f"RAM must be 1..{top:g} GB")
        out["ram_gb"] = gb
    if "model_id" in body:
        pick = next((c for c in choices or [] if c["model_id"] == body["model_id"]), None)
        if pick is None:
            raise ValueError(f"{body['model_id']!r} is not a model this miner can download")
        out["model_id"] = pick["model_id"]
    model = out.get("model_id", current_model_id)
    floor = next((c["min_ram_gb"] for c in choices or [] if c["model_id"] == model), 0.0)
    ram = out.get("ram_gb", offered_ram_gb)
    if ram is not None and floor > ram:
        raise ValueError(f"{model} needs at least {floor:g} GB of RAM offered")
    if not out:
        raise ValueError("nothing to change")
    return out


def save_settings(data_dir: Path, changes: dict[str, Any]) -> dict[str, Any]:
    merged = {**load_settings(data_dir), **changes}
    path = data_dir / SETTINGS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, indent=2), "utf-8")
    tmp.replace(path)
    return merged


# ------------------------------------------------------------------ stop / start

def stopped_requested(data_dir: Path, environ: dict[str, str] | None = None,
                      interactive: bool | None = None) -> bool:
    """Whether to start stopped. A stop from the page sets STOPPED_ENV for the
    restart it does, and leaves DATA_DIR/stopped for later starts. Someone
    typing the command in a terminal wants it to mine, so that clears the file."""
    env = os.environ if environ is None else environ
    if env.get(STOPPED_ENV) == "1":
        return True
    if not (data_dir / STOPPED_FILE).is_file():
        return False
    if sys.stdin.isatty() if interactive is None else interactive:
        mark_stopped(data_dir, False)
        print("[miner] it was stopped from the dashboard; mining again because you started it by hand")
        return False
    return True


def mark_stopped(data_dir: Path, stopped: bool) -> None:
    """Record a stop or start from the page, for this restart and later ones."""
    f = data_dir / STOPPED_FILE
    if stopped:
        f.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", "utf-8")
        os.environ[STOPPED_ENV] = "1"
    else:
        f.unlink(missing_ok=True)
        os.environ.pop(STOPPED_ENV, None)


class StoppedPull:
    """Stands in for the pull client while mining is stopped: no gateway, no jobs."""

    def __init__(self, miner_id: str) -> None:
        self.miner_id = miner_id
        self.jobs_done = self.jobs_failed = 0
        self.last_ok_at = self.last_job_at = self.last_error = None


def restart_process() -> None:
    """Start this miner again with the same arguments (applies new settings)."""
    args = [sys.executable, *sys.orig_argv[1:]] if hasattr(sys, "orig_argv") else [sys.executable, *sys.argv]
    for stream in (sys.stdout, sys.stderr):  # exec drops unflushed output (logs to a file or Docker)
        stream.flush()
    if os.name == "nt":
        # os.execv mangles arguments with spaces on Windows; start a fresh one instead.
        subprocess.Popen(args)
        os._exit(0)
    os.execv(sys.executable, args)


# ------------------------------------------------------------------ state

def _offered_ram_gb() -> float:
    from miner.capacity import _detect_ram_gb

    return _detect_ram_gb()


DEFAULT_EXPLORER_URL = "https://haruhi.io/explorer"


def explorer_link(address: str, base: str | None = None) -> str | None:
    """The block explorer page for a payout address, or None.

    testhrh1… addresses live on the testnet explorer, haruhi1… on mainnet."""
    base = (os.getenv("EXPLORER_URL", DEFAULT_EXPLORER_URL) if base is None else base).strip().rstrip("/")
    if not base or base.lower() == "off" or not base.startswith(("https://", "http://")):
        return None
    a = address.strip().lower()
    if a.startswith("testhrh1"):
        net = "testnet"
    elif a.startswith("haruhi1"):
        net = "mainnet"
    else:
        return None
    return f"{base}/{net}/address/{a}"


class MinerState:
    """What the page shows, read live from the running miner."""

    def __init__(self, *, worker: Any, pull: Any, gateway: str, chain_url: str,
                 payout_address: str, data_dir: Path, wallet_path: Path | None,
                 machine_ram_gb: float | None, http: Any = None,
                 frontier_url: str = "", frontier_link: str = "", stopped: bool = False,
                 model_locked: bool = False, model_note: str = "") -> None:
        # Frontier card: only on the founder's box, where FRONTIER_TRACKER_URL
        # points at scripts/frontier_tracker.py. Outside miners never see it.
        self.frontier_url = frontier_url.rstrip("/")
        self.frontier_link = frontier_link or "http://127.0.0.1:8770"
        self._frontier: dict[str, Any] | None = None
        self._frontier_at = 0.0
        self.worker = worker
        self.pull = pull
        self.stopped = stopped  # started stopped from the page: no model, no jobs
        self.model_locked = model_locked  # MODEL_PATH set: the picker is off
        self.model_note = model_note  # why a picked model was dropped at start, if it was
        self.gateway = gateway
        self.chain_url = chain_url.rstrip("/")
        self.payout_address = payout_address
        self.data_dir = data_dir
        self.wallet_path = wallet_path
        self.machine_ram_gb = machine_ram_gb
        self.cpu_count = os.cpu_count() or 1
        self.started_at = time.time()
        self.http = http or httpx.Client(timeout=10.0)
        self._balance: dict[str, Any] = {}
        self._balance_at = 0.0
        self._lock = threading.Lock()
        self.ask: Any = None  # miner.ask.AskService, set by the launcher when the Ask page is on

    def balance(self) -> dict[str, Any]:
        """Payout address balance from the chain, cached for 30 s."""
        with self._lock:
            if time.time() - self._balance_at < 30 and self._balance:
                return self._balance
        try:
            r = self.http.get(f"{self.chain_url}/wallet/balance/{self.payout_address}")
            r.raise_for_status()
            atoms = int(r.json().get("atoms") or 0)
            result = {"atoms": atoms, "coins": atoms / ATOMS_PER_COIN, "error": None}
        except Exception as exc:  # noqa: BLE001 - shown on the page, never fatal
            result = {**self._balance, "error": f"balance unavailable: {type(exc).__name__}"}
        with self._lock:
            self._balance, self._balance_at = result, time.time()
        return result

    def frontier(self) -> dict[str, Any] | None:
        """Frontier retirement summary from the tracker, cached for 60 s."""
        if not self.frontier_url:
            return None
        with self._lock:
            if self._frontier is not None and time.time() - self._frontier_at < 60:
                return self._frontier
        try:
            # The tracker only answers a localhost Host header (DNS rebinding guard).
            r = self.http.get(f"{self.frontier_url}/api/summary", headers={"Host": "127.0.0.1"})
            r.raise_for_status()
            result = {**r.json(), "link": self.frontier_link, "reachable": True}
        except Exception as exc:  # noqa: BLE001 - shown on the card
            result = {"link": self.frontier_link, "reachable": False,
                      "error": f"tracker unavailable: {type(exc).__name__}"}
        with self._lock:
            self._frontier, self._frontier_at = result, time.time()
        return result

    def status(self) -> dict[str, Any]:
        now = time.time()
        p, w = self.pull, self.worker
        last_ok = getattr(p, "last_ok_at", None)
        connected = last_ok is not None and now - last_ok < 90
        running = {
            "n_threads": getattr(w, "n_threads", None),
            "n_parallel": getattr(w, "parallel", None),
            "ram_gb": _offered_ram_gb(),
            "model_id": getattr(w, "model_id", None),
        }
        saved = load_settings(self.data_dir)
        return {
            "stopped": self.stopped,
            "checks_pending": w.checks_pending() if hasattr(w, "checks_pending") else None,
            "miner_id": p.miner_id or getattr(w, "miner_id", None),
            "gateway": self.gateway,
            "connected": connected,
            "last_ok_age_s": None if last_ok is None else round(now - last_ok),
            "last_error": getattr(p, "last_error", None),
            "model_id": getattr(w, "model_id", None),
            "backend": getattr(w, "backend", None),
            "jobs_done": p.jobs_done,
            "jobs_failed": p.jobs_failed,
            "last_job_age_s": None if not getattr(p, "last_job_at", None) else round(now - p.last_job_at),
            "uptime_s": round(now - self.started_at),
            "payout_address": self.payout_address,
            "explorer_url": explorer_link(self.payout_address),
            "balance": self.balance(),
            "has_seed": self._wallet_has_seed(),
            "wallet_path": str(self.wallet_path) if self.wallet_path else None,
            "running": running,
            "saved": saved,
            "restart_needed": not self.stopped and any(
                running.get(k) != v for k, v in saved.items() if k != "model_id" or not self.model_locked),
            "models": {"choices": model_choices(), "locked": self.model_locked, "note": self.model_note},
            "limits": {"cpu_count": self.cpu_count, "machine_ram_gb": self.machine_ram_gb},
            "frontier": self.frontier(),
        }

    def _store(self):
        if not self.wallet_path or not self.wallet_path.is_file():
            return None
        from wallet.store import WalletStore

        return WalletStore(self.wallet_path)

    def _wallet_has_seed(self) -> bool:
        store = self._store()
        return bool(store and store.has_seed())

    def seed_phrase(self) -> str | None:
        store = self._store()
        return store.mnemonic if store and store.has_seed() else None


# ------------------------------------------------------------------ http

def _host_only(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):
        return h[: h.find("]") + 1] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def make_handler(state: MinerState, restart: Callable[[], None]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "haruhi-miner-dashboard"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: polled every few seconds
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _local(self) -> bool:
            # DNS rebinding: a hostile site's name resolving to 127.0.0.1 still
            # sends its own name in Host.
            return _host_only(self.headers.get("Host", "")) in LOCAL_HOSTS

        def _same_origin(self) -> bool:
            # Browsers always send Origin on cross-site POSTs; require ours.
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers.get('Host', '')}":
                return False
            return self.headers.get("Content-Type", "").split(";")[0].strip() == "application/json"

        def do_GET(self) -> None:  # noqa: N802
            if not self._local():
                return self._send(403, b"dashboard is only served on localhost", "text/plain")
            if self.path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/status":
                return self._json(200, state.status())
            if self.path == "/api/ask":
                if state.ask is None:
                    return self._json(404, {"error": "the Ask page is off (ASK=0)"})
                return self._json(200, state.ask.status())
            self._send(404, b"not found", "text/plain")

        def _ask_post(self, action: str, body: Any) -> None:
            from miner.ask import AskError, save_limits, validate_limits

            ask = state.ask
            if ask is None:
                return self._json(404, {"error": "the Ask page is off (ASK=0)"})
            try:
                if action == "quote":
                    return self._json(200, ask.quote(body))
                if action == "pay":
                    return self._json(200, ask.pay(body))
                if action == "terms":
                    return self._json(200, {"terms": ask.accept_terms(body)})
                if action == "cancel":
                    ask.cancel()
                    return self._json(200, {"cancelled": True})
                if action == "limits":
                    return self._json(200, {"limits": save_limits(state.data_dir, validate_limits(body))})
            except AskError as exc:
                return self._json(exc.status, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                return self._json(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - one failed question must not kill the page
                return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._local() or not self._same_origin():
                return self._json(403, {"error": "forbidden"})
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 64_000)
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"error": "bad JSON"})
            if self.path == "/api/settings":
                try:
                    if "model_id" in body and state.model_locked:
                        raise ValueError("MODEL_PATH is set: this miner serves its own file")
                    current = None if state.model_locked else load_settings(state.data_dir).get(
                        "model_id", getattr(state.worker, "model_id", None))
                    changes = validate_settings(body, state.cpu_count, state.machine_ram_gb,
                                                model_choices(), _offered_ram_gb(), current)
                except (ValueError, TypeError) as exc:
                    return self._json(400, {"error": str(exc)})
                return self._json(200, {"saved": save_settings(state.data_dir, changes)})
            if self.path == "/api/seed":
                phrase = state.seed_phrase()
                if phrase is None:
                    return self._json(404, {"error": "this miner has no local seed phrase"})
                return self._json(200, {"seed": phrase})
            if self.path.startswith("/api/ask/"):
                return self._ask_post(self.path[len("/api/ask/"):], body)
            if self.path in ("/api/restart", "/api/stop", "/api/start"):
                want_stop = {"/api/restart": state.stopped, "/api/stop": True, "/api/start": False}[self.path]
                if self.path != "/api/restart" and want_stop == state.stopped:
                    return self._json(409, {"error": "already stopped" if want_stop else "already mining"})
                mark_stopped(state.data_dir, want_stop)
                self._json(200, {"restarting": True, "stopped": want_stop})
                threading.Timer(0.5, restart).start()
                return None
            self._json(404, {"error": "not found"})

    return Handler


def start(state: MinerState, host: str = "127.0.0.1", port: int = 8765,
          restart: Callable[[], None] = restart_process) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(state, restart))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="dashboard", daemon=True).start()
    return server


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Haruhi miner</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e3e1dc;--ok:#1f8a4c;--bad:#c2410c;--acc:#5b4bd6;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1d1d21;--ink:#ececef;--mute:#9a9aa3;--line:#2c2c33;--ok:#4ade80;--bad:#fb923c;--acc:#a397ff;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 12px}
.sub{color:var(--mute);margin:0 0 22px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
.big{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums}
.row{display:flex;justify-content:space-between;gap:12px;padding:5px 0;border-top:1px solid var(--line)}.row:first-of-type{border-top:0}
.row span:first-child{color:var(--mute)}.row span:last-child{text-align:right;overflow-wrap:anywhere}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px;background:var(--bad)}.dot.ok{background:var(--ok)}
code{font:13px ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
label{display:block;margin:12px 0 2px}label b{float:right;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--acc)}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:7px 14px;cursor:pointer;margin:10px 8px 0 0}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
.note{color:var(--mute);font-size:13px;margin:8px 0 0}.warn{color:var(--bad)}
#seed{display:none;margin-top:10px;padding:12px;border:1px dashed var(--bad);border-radius:8px}
.wide{grid-column:1/-1}
textarea,select,input[type=number]{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px}
textarea{width:100%;resize:vertical;min-height:90px}
.askrow{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}.askrow label{margin:10px 0 0}
.price{margin:12px 0 0;padding:10px 12px;border:1px solid var(--acc);border-radius:8px}
.qa{border-top:1px solid var(--line);padding:12px 0 4px;margin-top:12px}
.qa .q{color:var(--mute);white-space:pre-wrap;overflow-wrap:anywhere;max-height:4.5em;overflow:hidden}
.qa .a{white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0}
.limits{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}.limits input{width:120px}
summary{cursor:pointer;color:var(--mute);margin-top:14px}
</style></head><body><main>
<h1>Haruhi miner</h1><p class="sub" id="sub">connecting…</p>
<div class="grid">
 <section class="card wide" id="askcard" hidden><h2>Ask a model &middot; paid from this wallet</h2>
  <p class="note warn" id="askoff" hidden></p>
  <div class="price" id="aterms" hidden>
   <p id="atermstext"></p>
   <label>Type <b>I agree</b> to accept<br><input type="text" id="aagree" autocomplete="off"></label>
   <button class="primary" id="aaccept">Accept</button> <span class="note warn" id="atermserr"></span>
  </div>
  <div id="askform">
   <textarea id="q" maxlength="8000" placeholder="Ask anything, or paste text to summarize, translate or explain."></textarea>
   <div class="askrow">
    <label>Model<br><select id="amodel"></select></label>
    <label>Answer length<br><select id="alen"></select></label>
    <span class="note" id="aest"></span>
   </div>
   <button class="primary" id="aquote">Get price</button>
   <div class="price" id="aconfirm" hidden><div id="aprice"></div>
    <button class="primary" id="apay">Pay &amp; ask</button><button id="acancel">Cancel</button> <span class="note" id="acount"></span></div>
   <p class="note" id="await" hidden>Waiting for the answer. Validators check it before any coins move; this can take a minute.</p>
   <p class="note warn" id="aerr"></p>
  </div>
  <div id="ahist"></div>
  <details><summary>Spending limits &middot; <span id="aspent"></span></summary>
   <div class="limits">
    <label>Most per question (HRH)<br><input type="number" id="lq" min="0" step="1"></label>
    <label>Most per 24 hours (HRH)<br><input type="number" id="ld" min="0" step="1"></label>
    <button id="lsave">Save limits</button></div>
   <p class="note" id="lnote">The wallet refuses to sign anything above these. Questions and answers are kept only in memory, never on disk.</p>
  </details></section>
 <section class="card"><h2>Status</h2><div class="big" id="state">–</div>
  <div class="row"><span>Gateway</span><span id="gateway"></span></div>
  <div class="row"><span>Miner</span><span id="miner"></span></div>
  <div class="row"><span>Uptime</span><span id="uptime"></span></div>
  <p class="note warn" id="err"></p></section>
 <section class="card"><h2>Earned</h2><div class="big" id="coins">–</div>
  <div class="row"><span>Jobs done</span><span id="done"></span></div>
  <div class="row"><span>Jobs failed</span><span id="failed"></span></div>
  <div class="row"><span>Last job</span><span id="lastjob"></span></div>
  <p class="note" id="balerr"></p></section>
 <section class="card"><h2>Model</h2><div class="big" id="model" style="font-size:20px">–</div>
  <div class="row"><span>Backend</span><span id="backend"></span></div>
  <div class="row"><span>Threads</span><span id="rthreads"></span></div>
  <div class="row"><span>Batch slots</span><span id="rslots"></span></div>
  <div class="row"><span>RAM offered</span><span id="rram"></span></div></section>
 <section class="card wide" id="frontier" hidden><h2>Frontier box</h2>
  <div class="big" id="fverdict" style="font-size:20px">–</div>
  <p class="note" id="fexplain"></p>
  <div id="fsignals"></div>
  <div class="row"><span>Checklist items done</span><span id="fmanual"></span></div>
  <div class="row"><span>Drills passed (1 h, 24 h, 7 d offline)</span><span id="fdrills"></span></div>
  <div class="row"><span>Last checked</span><span id="fpolled"></span></div>
  <p class="note"><a id="flink" target="_blank" rel="noopener">Open the full checklist and drills</a></p></section>
 <section class="card wide"><h2>Payout wallet</h2>
  <div class="row"><span>Address</span><span><code id="addr"></code></span></div>
  <p class="note" id="xbox" hidden><a id="xlink" target="_blank" rel="noopener noreferrer">View this address on the block explorer</a> &middot; balance, payouts and every transaction</p>
  <div class="row"><span>Wallet file</span><span><code id="wpath"></code></span></div>
  <div id="seedbox"><button id="showseed">Show seed phrase</button>
  <p class="note">The seed phrase restores this wallet. Write it down on paper and keep it offline. Anyone who sees it can spend your coins.</p>
  <div id="seed"><code id="seedtext"></code></div></div></section>
 <section class="card wide"><h2>Settings</h2>
  <label for="pickmodel">Model</label><select id="pickmodel" style="width:100%"></select>
  <p class="note" id="modelnote"></p>
  <label for="threads">CPU threads <b id="vthreads"></b></label><input type="range" id="threads" min="1">
  <label for="slots">Batch slots (jobs at once) <b id="vslots"></b></label><input type="range" id="slots" min="1" max="16">
  <label for="ram">RAM offered to the network <b id="vram"></b></label><input type="range" id="ram" min="1" step="1">
  <button class="primary" id="save">Save</button><button id="restart">Restart miner</button><button id="stopstart">Stop mining</button>
  <p class="note" id="setnote">Changes apply when the miner restarts.</p></section>
</div></main>
<script>
const $=id=>document.getElementById(id);let loaded=false,stopped=false;
const ago=s=>s==null?"never":s<60?s+" s ago":s<3600?Math.round(s/60)+" min ago":Math.round(s/3600)+" h ago";
const dur=s=>s<3600?Math.round(s/60)+" min":s<86400?(s/3600).toFixed(1)+" h":(s/86400).toFixed(1)+" days";
async function post(path,body){const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body||{})});const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function renderFrontier(f){const box=$("frontier");box.hidden=!f;if(!f)return;
 $("flink").href=f.link;
 if(!f.reachable){$("fverdict").textContent="Tracker not reachable";$("fexplain").textContent=f.error||"";$("fsignals").innerHTML="";return}
 const retired=f.verdict==="retired";
 $("fverdict").innerHTML='<span class="dot'+(retired?' ok':'')+'"></span>'+(retired?"No longer needed":"Still needed");
 $("fexplain").textContent=retired?"Every signal held, the checklist is done and all three drills passed. This box is now an ordinary miner; you can turn it off.":"The network still depends on this box. It can step back when every signal below is met, the checklist is done and the 1 h, 24 h and 7 day offline drills pass.";
 const fmt=x=>x.value==null?"no data":x.unit==="share"?(x.value*100).toFixed(1)+"%":x.value;
 const mark=m=>m==null?"·":m?"✓":"✗";
 $("fsignals").innerHTML=f.signals.map(x=>'<div class="row"><span>'+esc(x.label)+' <small>(goal '+esc(x.goal)+')</small></span><span>'+esc(fmt(x))+' '+mark(x.met)+'</span></div>').join("");
 $("fmanual").textContent=f.manual_done+" of "+f.manual_total;
 $("fdrills").textContent=f.drills_passed.length?f.drills_passed.join(", "):"none yet";
 $("fpolled").textContent=f.polled_at?ago(Math.round(Date.now()/1000-f.polled_at)):"first check running";
 if(f.error)$("fexplain").textContent+=" ("+f.error+")"}
function bind(id,out,fmt){$(id).oninput=()=>$(out).textContent=fmt($(id).value)}
bind("threads","vthreads",v=>v);bind("slots","vslots",v=>v);bind("ram","vram",v=>v+" GB");
let models=null,modelNow=null;
function renderModels(){const m=models;if(!m)return;const sel=$("pickmodel"),ram=+$("ram").value,keep=sel.value||modelNow;
 sel.disabled=m.locked;
 if(m.locked){sel.innerHTML='<option>'+esc(modelNow||"")+'</option>';$("modelnote").textContent="MODEL_PATH is set: this miner serves its own GGUF file. Unset it to pick a model here.";return}
 sel.innerHTML=m.choices.map(c=>{const fits=c.min_ram_gb<=ram;return '<option value="'+esc(c.model_id)+'"'+(fits?'':' disabled')+'>'+
  esc(c.model_id)+' · '+esc(c.description)+(c.download_gb?' · '+c.download_gb+' GB download':'')+' · needs '+c.min_ram_gb+' GB'+(fits?'':' (more than offered)')+'</option>'}).join("");
 if(m.choices.some(c=>c.model_id===keep))sel.value=keep;
 const c=m.choices.find(x=>x.model_id===sel.value);
 $("modelnote").textContent=(m.note?m.note+" ":"")+(c&&sel.value!==modelNow?"Saving this switches the model on restart: it downloads "+(c.download_gb?c.download_gb+" GB ":"")+"and checks the file's hash first, and this page is away until that is done. If it fails, the miner goes back to its usual model.":"Only models with a pinned download are listed. Ones needing more RAM than you offer can't be picked: raise the RAM offered first.")}
$("pickmodel").onchange=renderModels;
async function refresh(){let s;try{s=await (await fetch("/api/status")).json()}catch(e){$("sub").textContent="miner not reachable";return}
 $("sub").textContent=(s.model_id||"")+" · "+(s.miner_id||"");
 stopped=s.stopped;$("stopstart").textContent=stopped?"Start mining":"Stop mining";$("stopstart").className=stopped?"primary":"";
 $("state").innerHTML='<span class="dot'+(s.connected?' ok':'')+'"></span>'+(stopped?"Stopped":s.connected?"Mining":"Not connected");
 $("gateway").textContent=s.gateway;$("miner").textContent=s.miner_id||"–";$("uptime").textContent=dur(s.uptime_s);
 $("err").textContent=stopped?"Stopped from this page: no model loaded, no jobs taken. "+(s.checks_pending?s.checks_pending+" earlier job(s) can still be spot-checked: keep the miner running until this reaches 0, or a missed check costs that job's pay.":"No earlier jobs are waiting on a spot check: you can shut the miner down."):s.connected?"":(s.last_error||"waiting for the gateway…");
 const b=s.balance||{};$("coins").textContent=b.coins!=null?b.coins.toLocaleString(undefined,{maximumFractionDigits:4})+" HRH":"–";
 $("balerr").textContent=b.error||"";$("done").textContent=s.jobs_done;$("failed").textContent=s.jobs_failed;$("lastjob").textContent=ago(s.last_job_age_s);
 $("model").textContent=s.model_id;$("backend").textContent=stopped?"not loaded (stopped)":s.backend;
 $("rthreads").textContent=s.running.n_threads;$("rslots").textContent=s.running.n_parallel;$("rram").textContent=s.running.ram_gb?s.running.ram_gb+" GB":"–";
 $("addr").textContent=s.payout_address;$("xbox").hidden=!s.explorer_url;if(s.explorer_url)$("xlink").href=s.explorer_url;$("wpath").textContent=s.wallet_path||"external address (MINER_ADDRESS)";
 $("seedbox").style.display=s.has_seed?"":"none";
 $("setnote").textContent=s.restart_needed?"Saved settings differ from what is running: restart the miner to apply.":"Changes apply when the miner restarts.";
 renderFrontier(s.frontier);
 if(!loaded){loaded=true;const L=s.limits,v={...s.running,...s.saved};
  $("threads").max=L.cpu_count;$("threads").value=v.n_threads||L.cpu_count;
  $("slots").value=v.n_parallel||4;$("ram").max=Math.max(1,Math.floor(L.machine_ram_gb||64));$("ram").value=Math.round(v.ram_gb||L.machine_ram_gb||8);
  ["threads","slots","ram"].forEach(id=>$(id).oninput());
  models=s.models;modelNow=s.saved.model_id||s.running.model_id;renderModels();
  const r=$("ram").oninput;$("ram").oninput=()=>{r();renderModels()}}}
$("save").onclick=async()=>{const body={n_threads:+$("threads").value,n_parallel:+$("slots").value,ram_gb:+$("ram").value};
 if(models&&!models.locked&&$("pickmodel").value&&$("pickmodel").value!==modelNow)body.model_id=$("pickmodel").value;
 try{await post("/api/settings",body);if(body.model_id)modelNow=body.model_id;renderModels();$("setnote").textContent="Saved. Restart the miner to apply."}catch(e){$("setnote").textContent="Not saved: "+e.message}};
$("restart").onclick=async()=>{$("setnote").textContent="Restarting… the miner finishes the jobs in hand, then reloads the model. This can take a minute.";try{await post("/api/restart")}catch(e){}};
$("stopstart").onclick=async()=>{
 if(!stopped&&!confirm("Stop mining? The miner finishes the jobs in hand, then unloads the model. This page stays open so you can start it again."))return;
 $("setnote").textContent=stopped?"Starting… the miner loads the model again. This can take a minute.":"Stopping… the miner finishes the jobs in hand, then unloads the model.";
 try{await post(stopped?"/api/start":"/api/stop")}catch(e){$("setnote").textContent=e.message}};
$("showseed").onclick=async()=>{const box=$("seed");if(box.style.display==="block"){box.style.display="none";$("showseed").textContent="Show seed phrase";return}
 try{const j=await post("/api/seed");$("seedtext").textContent=j.seed;box.style.display="block";$("showseed").textContent="Hide seed phrase"}catch(e){$("seedtext").textContent=e.message;box.style.display="block"}};
const MODEL_NAMES={"pouw-cpu-8b":"Qwen3-8B","gpt-oss-120b":"gpt-oss-120b (large)","tinyllama-1.1b-q4":"TinyLlama 1.1B (tiny)"};
const LEN_NAMES={100:"Short (~75 words)",250:"Medium (~190 words)",500:"Long (~375 words)",1000:"Very long (~750 words)"};
const hrh=x=>x==null?"?":(+x).toLocaleString(undefined,{maximumFractionDigits:2})+" HRH";
let ask=null,quote=null,qtimer=null;
const THINKS={"gpt-oss-120b":250};  // models that reason before answering: shorter limits cut the answer off
function estimate(){if(!ask)return;const m=ask.models.find(x=>x.id===$("amodel").value);
 if(!m){$("aest").textContent="";return}
 if(m.self_only){$("aest").innerHTML='<span class="warn">'+esc(SELF_ONLY_TEXT)+'</span>';$("aquote").disabled=true;return}
 $("aquote").disabled=false;
 let t="about "+hrh(m.estimate[$("alen").value])+" (you pay for the full length, even if the answer is shorter)";
 if(THINKS[m.id]&&+$("alen").value<THINKS[m.id])t+=". This model thinks before it answers, so short lengths often cut the answer off: Medium or longer is safer.";
 $("aest").textContent=t}
const SELF_ONLY_TEXT="Only your own miner serves this model right now, and a wallet can't pay itself. Pick another model.";
function renderTerms(t){const need=!!(t&&t.required&&!t.accepted);$("aterms").hidden=!need;
 if(need){const a=u=>'<a href="'+esc(u)+'" target="_blank" rel="noopener">'+esc(u)+'</a>';
  $("atermstext").innerHTML='This gateway asks you to accept its terms (version <b>'+esc(t.version)+'</b>) before your first question. Read the '+
  'terms of service ('+a(t.terms_url)+'), the privacy notice ('+a(t.privacy_url)+') and the risk notice ('+a(t.risk_url)+').'}
 $("aquote").disabled=need||$("aquote").disabled;return need}
function renderHistory(h){$("ahist").innerHTML=h.map(e=>'<div class="qa"><div class="q">'+esc(e.prompt)+'</div><div class="a">'+esc(e.answer)+'</div>'+
 (e.cut_off?'<p class="note warn">The answer hit the length limit and may be cut off. Ask again with a longer length.</p>':'')+'<p class="note">'+esc(MODEL_NAMES[e.model]||e.model)+' on '+esc(e.miner_id)+' &middot; paid '+esc(hrh(e.paid))+' &middot; '+esc(e.seconds)+' s &middot; '+
 (e.verified?'<span style="color:var(--ok)">proof checked</span>':'<span class="warn">proof problems: '+esc(e.problems.join("; "))+'</span>')+
 ' &middot; <code title="payment">'+esc(String(e.txid).slice(0,12))+'…</code></p></div>').join("")}
async function loadAsk(first){let a;try{const r=await fetch("/api/ask");if(r.status===404){$("askcard").hidden=true;return}a=await r.json()}catch(e){return}
 ask=a;$("askcard").hidden=false;
 if(!a.enabled){$("askoff").hidden=false;$("askoff").textContent=a.why_disabled;$("askform").hidden=true}
 $("aspent").textContent="spent "+hrh(a.spent_24h)+" of "+hrh(a.limits.max_per_day)+" in the last 24 hours";
 if(first){$("lq").value=a.limits.max_per_question;$("ld").value=a.limits.max_per_day;
  $("alen").innerHTML=a.token_choices.map(n=>'<option value="'+n+'"'+(n===250?' selected':'')+'>'+esc(LEN_NAMES[n]||n+" tokens")+'</option>').join("")}
 const keep=$("amodel").value;
 $("amodel").innerHTML=a.models.map(m=>'<option value="'+esc(m.id)+'">'+esc(MODEL_NAMES[m.id]||m.id)+(m.self_only?' (only your miner serves it)':'')+'</option>').join("");
 if(a.models.some(m=>m.id===keep&&!m.self_only))$("amodel").value=keep;else{const d=a.models.find(m=>m.default&&!m.self_only)||a.models.find(m=>!m.self_only);if(d)$("amodel").value=d.id}
 if(!a.models.length)$("aerr").textContent=a.models_error||"No model is being served right now.";
 renderHistory(a.history);estimate();renderTerms(a.terms)}
function showQuote(q){quote=q;$("aconfirm").hidden=false;$("aquote").hidden=true;
 $("aprice").innerHTML='<b>'+esc(hrh(q.total))+'</b> for '+esc(MODEL_NAMES[q.model]||q.model)+' on miner <code>'+esc(q.miner_id)+'</code> ('+esc(hrh(q.to_miner))+' to the miner, '+esc(hrh(q.burned))+' burned). Charged only if the answer passes validation.';
 let left=Math.floor(q.expires_in);clearInterval(qtimer);
 const t=()=>{$("acount").textContent="price held for "+left+" s";if(left--<=0){clearInterval(qtimer);resetAsk();$("aerr").textContent="The price expired. Get a new one."}};t();qtimer=setInterval(t,1000)}
function resetAsk(){quote=null;clearInterval(qtimer);$("aconfirm").hidden=true;$("aquote").hidden=false;$("await").hidden=true;
 ["aquote","apay","q","amodel","alen"].forEach(id=>$(id).disabled=false);estimate();if(ask)renderTerms(ask.terms)}
$("amodel").onchange=estimate;$("alen").onchange=estimate;
$("aquote").onclick=async()=>{$("aerr").textContent="";$("aquote").disabled=true;
 try{showQuote(await post("/api/ask/quote",{prompt:$("q").value,model:$("amodel").value,max_tokens:+$("alen").value}))}
 catch(e){$("aerr").textContent=e.message;resetAsk();loadAsk(false)}};
$("aaccept").onclick=async()=>{$("atermserr").textContent="";
 try{await post("/api/ask/terms",{version:ask&&ask.terms?ask.terms.version:"",text:$("aagree").value});$("aagree").value="";$("aquote").disabled=false;loadAsk(false)}
 catch(e){$("atermserr").textContent=e.message}};
$("acancel").onclick=async()=>{resetAsk();try{await post("/api/ask/cancel")}catch(e){}};
$("apay").onclick=async()=>{if(!quote)return;clearInterval(qtimer);$("acount").textContent="";$("aerr").textContent="";
 ["apay","q","amodel","alen"].forEach(id=>$(id).disabled=true);$("acancel").hidden=true;$("await").hidden=false;
 try{await post("/api/ask/pay",{job_id:quote.job_id});$("q").value=""}catch(e){$("aerr").textContent=e.message}
 $("acancel").hidden=false;resetAsk();loadAsk(false);refresh()};
$("lsave").onclick=async()=>{try{await post("/api/ask/limits",{max_per_question:+$("lq").value,max_per_day:+$("ld").value});$("lnote").textContent="Saved.";loadAsk(false)}catch(e){$("lnote").textContent="Not saved: "+e.message}};
refresh();setInterval(refresh,5000);loadAsk(true);setInterval(()=>{if(!quote)loadAsk(false)},60000);
</script></body></html>
"""

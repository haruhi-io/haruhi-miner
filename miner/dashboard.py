"""Local miner dashboard.

A small page on http://127.0.0.1:8765 that shows what the miner is doing
(connection, model, jobs, coins earned, payout address), reveals the wallet's
seed phrase for backup, sends coins from the payout wallet to another one
(reviewed first, signed with the Ask page's key: miner/ask.py), and lets you
change the model, threads, batch slots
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

Standard library only. Becomes the UI of the desktop miner.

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


class AllPulls:
    """One view of the pull clients of every gateway this miner serves, for the page."""

    def __init__(self, pulls: list[Any]) -> None:
        self.pulls = pulls

    @staticmethod
    def _live(pull: Any) -> bool:
        return pull.last_ok_at is not None and time.time() - pull.last_ok_at < CONNECTED_S

    def _latest(self, name: str) -> float | None:
        return max((v for p in self.pulls if (v := getattr(p, name)) is not None), default=None)

    @property
    def miner_id(self) -> str | None:
        return next((p.miner_id for p in self.pulls if p.miner_id), None)

    @property
    def jobs_done(self) -> int:
        return sum(p.jobs_done for p in self.pulls)

    @property
    def jobs_failed(self) -> int:
        return sum(p.jobs_failed for p in self.pulls)

    @property
    def last_ok_at(self) -> float | None:
        return self._latest("last_ok_at")

    @property
    def last_job_at(self) -> float | None:
        return self._latest("last_job_at")

    @property
    def last_error(self) -> str | None:
        return next((p.last_error for p in self.pulls if p.last_error), None)

    @property
    def gateways(self) -> str:
        """Every gateway; while one answers, those whose polls fail are marked."""
        some = any(self._live(p) for p in self.pulls)
        return ", ".join(p.gateway + (" (not answering)" if some and p.last_error and not self._live(p) else "")
                         for p in self.pulls)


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


def _in_container() -> bool:
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def _wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text("utf-8", errors="ignore").lower()
    except OSError:
        return False


def can_reveal_folder() -> bool:
    """True when this machine can open a folder in a file manager."""
    if _in_container():
        return False
    if sys.platform in ("win32", "darwin") or _wsl():
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def reveal_wallet_folder(path: Path) -> None:
    """Open the wallet's folder, selecting the file when the desktop can."""
    folder = path.resolve().parent
    target = path.resolve()
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(target)])
        return
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
        return
    if _wsl():
        win = subprocess.check_output(["wslpath", "-w", str(target)], text=True).strip()
        subprocess.Popen(["explorer.exe", "/select,", win])
        return
    subprocess.Popen(["xdg-open", str(folder)])


BOND_FEE_ATOMS = 1000  # the chain's MIN_TX_FEE_ATOMS
CONNECTED_S = 90  # a poll answered this recently counts as connected (a poll waits 25 s)


class MinerState:
    """What the page shows, read live from the running miner."""

    def __init__(self, *, worker: Any, pull: Any, gateway: str, chain_url: str,
                 payout_address: str, data_dir: Path, wallet_path: Path | None,
                 machine_ram_gb: float | None, http: Any = None,
                 frontier_url: str = "", frontier_link: str = "", stopped: bool = False,
                 model_locked: bool = False, model_note: str = "", route: Any = None) -> None:
        from miner.route import Route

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
        self.route = route or Route([gateway], [chain_url])  # which gateway and chain to ask now
        self.payout_address = payout_address
        self.data_dir = data_dir
        self.wallet_path = wallet_path
        self.machine_ram_gb = machine_ram_gb
        self.cpu_count = os.cpu_count() or 1
        self.started_at = time.time()
        self.http = http or httpx.Client(timeout=10.0)
        self._balance: dict[str, Any] = {}
        self._balance_at = 0.0
        self._deposit: dict[str, Any] = {}
        self._deposit_at = 0.0
        self._lock = threading.Lock()
        self.ask: Any = None  # miner.ask.AskService, set by the launcher when the Ask page is on

    def balance(self) -> dict[str, Any]:
        """Payout address balance from the chain, cached for 30 s."""
        with self._lock:
            if time.time() - self._balance_at < 30 and self._balance:
                return self._balance
        try:
            r = self.http.get(f"{self.route.pick()[1]}/wallet/balance/{self.payout_address}")
            r.raise_for_status()
            atoms = int(r.json().get("atoms") or 0)
            result = {"atoms": atoms, "coins": atoms / ATOMS_PER_COIN, "error": None}
        except Exception as exc:  # noqa: BLE001 - shown on the page, never fatal
            result = {**self._balance, "error": f"balance unavailable: {type(exc).__name__}"}
        with self._lock:
            self._balance, self._balance_at = result, time.time()
        return result

    def judging(self) -> bool:
        """Whether this miner judges others' work: on unless VALIDATE=0, and
        only with the payout key on this machine (launcher's _start_validator)."""
        off = os.getenv("VALIDATE", "1").strip().lower() in ("0", "false", "no", "off")
        return not off and self._payout_keypair() is not None

    def _payout_keypair(self):
        store = self._store()
        if store is None:
            return None
        label = next((a.label for a in store.accounts if a.address == self.payout_address), None)
        return store.keypair(label) if label is not None else None

    def deposit(self) -> dict[str, Any]:
        """The payout address's validator deposit from the chain, cached for 30 s
        (docs/validators.md): judging needs it once the chain requires deposits."""
        with self._lock:
            if time.time() - self._deposit_at < 30 and self._deposit:
                return self._deposit
        try:
            r = self.http.get(f"{self.route.pick()[1]}/bond/{self.payout_address}")
            r.raise_for_status()
            d = r.json()
            result = {
                "bonded_coins": int(d.get("bonded_atoms") or 0) / ATOMS_PER_COIN,
                "min_coins": int(d.get("min_bond_atoms") or 0) / ATOMS_PER_COIN,
                "required": bool(d.get("bond_required")),
                "can_validate": bool(d.get("can_validate")),
                "unbonding_coins": sum(int(u.get("atoms") or 0) for u in d.get("unbonding") or []) / ATOMS_PER_COIN,
                "unbond_delay_blocks": int(d.get("unbond_delay_blocks") or 0),
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - shown on the card
            result = {**self._deposit, "error": f"deposit unavailable: {type(exc).__name__}"}
        with self._lock:
            self._deposit, self._deposit_at = result, time.time()
        return result

    def change_deposit(self, body: Any) -> dict[str, Any]:
        """Bond or start unbonding `coins` from the payout wallet (a signed bond
        transaction, wallet/bond.py). Raises ValueError with a reason to show."""
        from wallet.bond import build_signed_bond

        kind = str((body or {}).get("kind") or "")
        if kind not in ("bond", "unbond"):
            raise ValueError("kind must be bond or unbond")
        try:
            coins = float((body or {}).get("coins"))
        except (TypeError, ValueError):
            raise ValueError("enter an amount in HRH") from None
        atoms = int(round(coins * ATOMS_PER_COIN))
        if not atoms > 0 or coins != coins:
            raise ValueError("the amount must be more than 0")
        kp = self._payout_keypair()
        if kp is None:
            raise ValueError("the payout key is not on this machine, so this miner can't hold a deposit")
        fee = BOND_FEE_ATOMS
        chain = self.route.pick(fresh=True)[1]  # one node for the nonce and the send
        if kind == "bond":
            have = int(self.http.get(f"{chain}/wallet/balance/{self.payout_address}").json().get("atoms") or 0)
            if atoms + fee > have:
                raise ValueError(f"the wallet holds {have / ATOMS_PER_COIN:g} HRH; a deposit of {coins:g} "
                                 f"needs {(atoms + fee) / ATOMS_PER_COIN:g} with the fee")
        else:
            bonded = int(self.http.get(f"{chain}/bond/{self.payout_address}").json().get("bonded_atoms") or 0)
            if atoms > bonded:
                raise ValueError(f"the deposit is {bonded / ATOMS_PER_COIN:g} HRH")
        nonce = int(self.http.get(f"{chain}/wallet/nonce/{self.payout_address}").json()["next_nonce"])
        tx = build_signed_bond(keypair=kp, from_address=self.payout_address, kind=kind, atoms=atoms,
                               nonce=nonce, fee_atoms=fee)
        r = self.http.post(f"{chain}/bond/send", json=tx.model_dump())
        if r.status_code >= 400:
            try:
                why = r.json().get("detail") or r.text
            except ValueError:
                why = r.text
            raise ValueError(f"the chain refused it: {why}")
        with self._lock:
            self._deposit_at = self._balance_at = 0.0  # show the change on the next poll
        return {"txid": tx.txid, "kind": kind, "coins": coins}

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
        connected = last_ok is not None and now - last_ok < CONNECTED_S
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
            "gateway": getattr(p, "gateways", None) or self.gateway,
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
            "wallet_can_download": bool(self.wallet_path and self.wallet_path.is_file()),
            "wallet_can_reveal": bool(self.wallet_path and self.wallet_path.is_file() and can_reveal_folder()),
            "running": running,
            "saved": saved,
            "restart_needed": not self.stopped and any(
                running.get(k) != v for k, v in saved.items() if k != "model_id" or not self.model_locked),
            "models": {"choices": model_choices(), "locked": self.model_locked, "note": self.model_note},
            "limits": {"cpu_count": self.cpu_count, "machine_ram_gb": self.machine_ram_gb},
            "frontier": self.frontier(),
            "deposit": self.deposit(),
            "judging": self.judging(),
        }

    def _store(self):
        if not self.wallet_path or not self.wallet_path.is_file():
            return None
        from haruhi_wallet.store import WalletStore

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
            from miner.ask import AskError, browse, save_limits, validate_limits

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
                # Picking the payout key's wallet file. POST (same-origin) even for the
                # listing, so another site can't read this machine's folder names.
                if action == "browse":
                    return self._json(200, browse(str((body or {}).get("dir") or ""), state.data_dir))
                if action == "wallet":
                    return self._json(200, {"wallet": ask.choose_wallet(body)})
                if action == "forget":
                    return self._json(200, {"wallet": ask.forget_wallet()})
                if action == "send_check":
                    return self._json(200, ask.send_check(body))
                if action == "send":
                    entry = ask.send(body)
                    with state._lock:
                        state._balance_at = 0.0  # show the new balance on the next poll
                    return self._json(200, entry)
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
            # A wallet file picked in the browser is sent whole: post-quantum keys are big.
            cap = 1_200_000 if self.path == "/api/ask/wallet" else 64_000
            try:
                n = min(int(self.headers.get("Content-Length") or 0), cap)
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
            if self.path == "/api/wallet/download":
                path = state.wallet_path
                if not path or not path.is_file():
                    return self._json(404, {"error": "this miner has no local wallet file"})
                data = path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", 'attachment; filename="wallet.json"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(data)
                return None
            if self.path == "/api/wallet/reveal":
                path = state.wallet_path
                if not path or not path.is_file():
                    return self._json(404, {"error": "this miner has no local wallet file"})
                if not can_reveal_folder():
                    return self._json(409, {"error": "this miner has no desktop to open the wallet folder"})
                try:
                    reveal_wallet_folder(path)
                except (OSError, subprocess.SubprocessError) as exc:
                    return self._json(500, {"error": f"could not open the wallet folder ({type(exc).__name__})"})
                return self._json(200, {"opened": True})
            if self.path == "/api/bond":
                try:
                    return self._json(200, state.change_deposit(body))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:  # noqa: BLE001 - shown on the card
                    return self._json(502, {"error": f"could not reach the chain ({type(exc).__name__})"})
            if self.path.startswith("/api/ask/"):
                return self._ask_post(self.path[len("/api/ask/"):], body)
            if self.path in ("/api/send/check", "/api/send"):  # signed with the Ask page's key
                return self._ask_post("send_check" if self.path == "/api/send/check" else "send", body)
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
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Nunito:wght@500;600;700;800&display=swap" rel="stylesheet">
<link rel="icon" href="data:image/png;base64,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">
<style>
:root{
  --bg:#fdfbf7;--card:#fffdf9;--ink:#2d2a26;--mute:#7a7165;--line:#efe7d6;--div:#f2ece1;
  --gold:#f6c959;--goldtint:#fef4d6;--amber:#c98a18;--head:#b0893e;--ok:#2f9e6b;--oktint:#e3f6ec;
  --acc:#6c5ce7;--acctint:#edeaff;--bad:#c45c26;--badtint:#fde8dc;--cream:#fbf7ee;
  --shadow:0 12px 30px rgba(168,132,64,.10),0 2px 8px rgba(168,132,64,.05);
  color-scheme:light
}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:radial-gradient(1200px 500px at 50% -80px,#fff8e8 0%,var(--bg) 55%);color:var(--ink);font:15.5px/1.5 Nunito,"Segoe UI",system-ui,sans-serif}
main{max-width:940px;margin:0 auto;padding:22px 18px 56px}
.ico{width:17px;height:17px;flex:0 0 auto;stroke:currentColor;fill:none;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
.ico.sm{width:14px;height:14px}
.ico.fill{fill:currentColor;stroke:none}
h1{font-size:26px;margin:0;letter-spacing:-.03em;display:flex;align-items:center;gap:8px;font-weight:800}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--head);margin:0 0 12px;display:flex;align-items:center;gap:7px;font-weight:800}
.top{display:flex;justify-content:space-between;align-items:center;gap:16px;margin:0 0 18px}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.logo{width:58px;height:58px;flex:0 0 auto;object-fit:contain;filter:drop-shadow(0 4px 8px rgba(196,146,40,.16))}
.subrow{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:3px}
.sub{color:var(--mute);margin:0;font-size:14px;font-weight:600}
.pills{display:flex;gap:8px;align-items:center;flex:0 0 auto}
.pill{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:5px 11px;font-size:12.5px;font-weight:800;line-height:1.2;border:1px solid transparent}
.pill.gold{background:var(--goldtint);color:#9a7010;border-color:#f3e0ae}
.pill.ok{background:var(--oktint);color:var(--ok);border-color:#c7ead6}
.pill.bad{background:var(--badtint);color:var(--bad);border-color:#f0cbb8}
.pill.ver{background:#fff8ea;color:#8a7a62;border-color:#eadfc8;font-weight:700}
.pill.llm{background:var(--acctint);color:var(--acc);border-color:#d9d3ff;font-size:11px;padding:2px 8px;letter-spacing:.04em}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 18px 16px;box-shadow:var(--shadow)}
.card.ask{padding-top:18px;position:relative;overflow:hidden;border-radius:16px}
.card.ask:before{content:"";position:absolute;left:0;right:0;top:0;height:5px;background:linear-gradient(90deg,#f8d56a,#f0b429 55%,#f6c959)}
.big{font-size:30px;font-weight:800;font-variant-numeric:tabular-nums;margin:0 0 10px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.big.earn{color:var(--amber)}
.big.mine{color:var(--ok);font-size:28px}
.big.mine.off{color:var(--bad)}
.big.mine.stop{color:var(--mute)}
.row{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:8px 0;border-top:1px solid var(--div)}
.row:first-of-type{border-top:0}
.row span:first-child{color:var(--mute);font-weight:600}
.row span:last-child,.row .val{text-align:right;overflow-wrap:anywhere;min-width:0;max-width:78%;font-weight:700}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--bad);flex:0 0 auto}
.dot.ok{background:var(--ok);box-shadow:0 0 0 3px #d8f3e4}
code,.mono{font:12.5px/1.4 ui-monospace,Consolas,"Cascadia Mono",monospace;overflow-wrap:anywhere}
.monopill{display:inline-flex;align-items:center;gap:8px;max-width:100%;background:var(--cream);border:1px solid var(--line);border-radius:999px;padding:5px 8px 5px 12px;flex-wrap:wrap}
.monopill code{min-width:0;white-space:normal;word-break:break-all}
#gateway,#wpath,#addr{word-break:break-all}
.addrrow{align-items:center}
.addrrow .val{max-width:86%;flex:1}
.addrpill{width:100%;justify-content:space-between;border-radius:12px;flex-wrap:nowrap}
.addrpill code{font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
button.monopill,button.copybtn{margin:0}
.copybtn,.monopill.copyable{cursor:pointer}
.copybtn{display:inline-flex;align-items:center;gap:5px;flex:0 0 auto;white-space:nowrap;border:0;background:transparent;color:var(--mute);font:800 12px/1 Nunito,inherit;padding:4px 6px;margin:0;border-radius:8px}
.walletblock{padding:10px 0;border-top:1px solid var(--div)}
.walletblock:first-of-type{border-top:0;padding-top:2px}
.walletlabel{display:block;color:var(--mute);font-weight:600;margin:0 0 6px}
.walletline{display:flex;align-items:center;gap:8px;width:100%;min-width:0;background:var(--cream);border:1px solid var(--line);border-radius:12px;padding:8px 10px 8px 12px}
.walletline code{flex:1;min-width:0;overflow-wrap:anywhere;word-break:break-word;font-size:12.5px;line-height:1.45}
.walletactions{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.walletactions button{margin:0}
.copybtn:hover,.monopill.copyable:hover{color:var(--ink);background:#f3ead8}
.copybtn.copied,.monopill.copied{color:var(--ok)}
label{display:block;margin:12px 0 2px;color:var(--ink);font-size:13.5px;font-weight:700}
label b{float:right;font-variant-numeric:tabular-nums;color:var(--ink)}
input[type=range]{width:100%;accent-color:var(--acc)}
button{font:inherit;font-weight:700;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:12px;padding:8px 14px;cursor:pointer;margin:10px 8px 0 0}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff;display:inline-flex;align-items:center;gap:7px;box-shadow:0 8px 16px rgba(108,92,231,.22);transition:transform .15s ease,box-shadow .15s ease}
button.primary:hover{transform:translateY(-1px);box-shadow:0 12px 20px rgba(108,92,231,.28)}
button.primary:disabled{opacity:.55;transform:none;box-shadow:none;cursor:default}
.note{color:var(--mute);font-size:13px;margin:8px 0 0}.warn{color:var(--bad)}
#seed{display:none;margin-top:10px;padding:12px;border:1px dashed var(--bad);border-radius:12px;background:#fff8f3}
.wide{grid-column:1/-1}
textarea,select,input[type=number],input[type=text]{font:inherit;color:var(--ink);background:var(--cream);border:1px solid #eadfc8;border-radius:12px;padding:10px 12px}
textarea{width:100%;resize:vertical;min-height:102px;padding:13px 15px;background:#fbf7ee}
textarea:focus,select:focus,input:focus{outline:2px solid #f0ddb0;outline-offset:1px}
.askrow{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-end;margin-top:6px}
.askrow label{margin:10px 0 0;min-width:210px;flex:0 1 240px}
.selectwrap{position:relative;display:block;margin-top:5px}
.selectwrap .ico{position:absolute;left:11px;top:50%;transform:translateY(-50%);color:#6b6258;pointer-events:none}
.selectwrap select{width:100%;appearance:none;padding:10px 34px 10px 36px;background-color:var(--cream);background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' fill='none' stroke='%237a7165' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m4 6 4 4 4-4'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 10px center}
.notice{display:flex;align-items:center;gap:8px;margin:12px 0 0;padding:10px 13px;background:var(--goldtint);border:1px solid #f3e0ae;border-radius:12px;color:#8a6410;font-size:13.5px;font-weight:700}
.notice.warn{background:var(--badtint);border-color:#f0cbb8;color:var(--bad)}
.notice .ico{color:#c4921a}
.price{margin:12px 0 0;padding:12px;border:1px solid #ddd6ff;border-radius:12px;background:var(--acctint)}
.convo{margin:16px -18px 0;padding:14px 18px 12px;background:#fcf9f2;border-top:1px solid #efe7d6;border-bottom:1px solid #efe7d6;min-width:0;max-width:calc(100% + 36px)}
.convohead{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:0 0 14px;min-width:0}
.convotitle{display:inline-flex;align-items:center;gap:7px;color:#2d2a26;font-size:14px;font-weight:800}
.convotitle .ico{color:#b0893e}
.convocount{display:inline-flex;align-items:center;background:#f7f1e4;border:1px solid #eadfc8;border-radius:999px;padding:3px 10px;color:#8a7a62;font-size:12px;font-weight:800}
.turn{display:flex;flex-direction:column;gap:12px;margin:0 0 16px;min-width:0;max-width:100%}
.turn:last-child{margin-bottom:4px}
.msg{display:flex;align-items:flex-start;gap:10px;min-width:0}
.avatar{width:28px;height:28px;border-radius:50%;flex:0 0 auto;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:800;margin-top:2px}
.avatar.u{background:#f5eedc;border:1px solid #e6dcc6;color:#6b6258}
.avatar.bot{background:#edeaff;border:1px solid #d9d3ff;color:#5b4bc4}
.avatar.bot .ico{width:15px;height:15px}
.stack{min-width:0;flex:1}
.meta{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px;margin:0 0 6px;font-size:13px}
.meta b{color:#2d2a26;font-weight:800}
.meta .role,.meta .when,.meta .dotsep{color:#8c8275;font-weight:600}
.bubble{width:fit-content;max-width:85%;background:#f8f2e4;border:1px solid #ebe2cf;border-radius:12px;padding:10px 14px;color:#2d2a26;white-space:pre-wrap;overflow-wrap:anywhere}
.reply{background:#fffdf9;border:1px solid #efe7d6;border-radius:12px;padding:14px 16px;min-width:0;max-width:100%}
.reply .body{color:#2d2a26;font-size:15px;line-height:1.55;overflow-wrap:anywhere}
.reply .body p{margin:0 0 .7em}
.reply .body p:last-child{margin-bottom:0}
.reply .body pre{margin:.7em 0;padding:10px 12px;background:#f8f2e4;border:1px solid #ebe2cf;border-radius:10px;overflow:auto}
.reply .body pre:last-child{margin-bottom:0}
.reply .body code{font:13px/1.45 ui-monospace,Consolas,"Cascadia Mono",monospace}
.metafoot{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-top:12px}
.metapills{display:flex;flex-wrap:wrap;gap:6px;min-width:0;max-width:100%;flex:1 1 220px}
.mpill{display:inline-flex;align-items:center;gap:5px;max-width:100%;min-width:0;border-radius:999px;padding:3px 9px;font-size:12px;font-weight:800;line-height:1.3;border:1px solid transparent;white-space:normal;overflow-wrap:anywhere;word-break:break-word}
.mpill.model{background:#edeaff;color:#5b4bc4}
.mpill.ok{background:#e3f6ec;color:#1f7a50}
.mpill.warn{background:#fef4d6;color:#8a6116}
.mpill.bad{background:#fde8dc;color:#c45c26}
.mpill.cost{background:#fef4d6;color:#8a6116}
.mpill.time{background:#e6f2ff;color:#2b6cb0}
.mpill.cream{background:#f7f3ea;border-color:#e8dfd0;color:#6b6258}
.mpill.mono,.mpill.mono a,.mpill.mono code{font:12px/1.3 ui-monospace,Consolas,"Cascadia Mono",monospace}
.mpill.mono a{color:inherit;text-decoration:none}
.mpill.mono a:hover{text-decoration:underline}
button.mpill{margin:0;cursor:pointer;white-space:normal;text-align:left}
button.mpill:hover{filter:brightness(.97)}
.acts{display:flex;align-items:center;gap:2px;margin-left:auto}
.iconact{position:relative;display:inline-flex;align-items:center;justify-content:center;border:0;background:transparent;color:#8c8275;padding:4px;margin:0;border-radius:8px;cursor:pointer}
.iconact:hover{color:#2d2a26;background:#f3ead8}
.iconact.copied{color:var(--ok)}
.iconact.copied:after{content:"Copied!";position:absolute;right:0;bottom:calc(100% + 4px);background:#2d2a26;color:#fff;border-radius:8px;padding:3px 7px;font:800 11px/1.2 Nunito,inherit;white-space:nowrap}
.flist{list-style:none;margin:10px 0 0;padding:0;max-height:260px;overflow:auto;border:1px solid #eadfc8;border-radius:12px;background:var(--card)}
.flist li{padding:7px 12px;border-top:1px solid var(--div);cursor:pointer;overflow-wrap:anywhere;font-weight:600}
.flist li:first-child{border-top:0}
.flist li:hover{background:#f3ead8}
.flist li.dir:before{content:"📁 "}
.flist li.file:before{content:"🔑 "}
.flist li.empty{cursor:default;color:var(--mute)}
.limits{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end}.limits input{width:120px}
.apiblurb{margin:14px 0 0;padding:12px 14px;background:#fffdf9;border:1px solid #efe7d6;border-radius:12px;color:#2d2a26;font-size:13.5px;line-height:1.5}
.apiblurb a{font-weight:800}
.limitsfoot{margin-top:14px}
.limitsfoot summary{cursor:pointer;color:var(--mute);display:flex;justify-content:space-between;align-items:center;gap:12px;list-style:none;font-weight:700}
.limitsfoot summary::-webkit-details-marker{display:none}
.limitsfoot summary .left{display:flex;align-items:center;gap:6px}
.limitsfoot summary .left:before{content:"▾";color:#b0893e;font-size:12px}
.meter{display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--acc);font-variant-numeric:tabular-nums;flex:0 0 auto;font-weight:800}
.track{width:96px;height:7px;border-radius:99px;background:#f3e6c4;overflow:hidden}
.track>i{display:block;height:100%;width:0;background:linear-gradient(90deg,#f6c959,#e0b13a);border-radius:99px}
.modelname{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
a{color:var(--acc);font-weight:700}
.xline{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.spark{color:#e0b13a}
.ico.gold{color:#d4a017}
.ico.ok{color:#2f9e6b}
.ico.rose{color:#d46a8a}
.ico.wallet{color:#c4843a}
@media (max-width:780px){
  .grid{grid-template-columns:1fr}
  .top{flex-direction:column;align-items:flex-start}
  .pills{align-self:flex-start}
  .limitsfoot summary{flex-direction:column;align-items:flex-start}
  .row{align-items:flex-start;flex-wrap:wrap;flex-direction:column;gap:4px}
  .row span:last-child,.row .val{max-width:100%;text-align:left;width:100%}
  .addrpill{flex-wrap:wrap}
  .addrpill code{white-space:normal}
  .askrow label{flex-basis:100%}
  .subrow{max-width:100%}
  h1{font-size:22px}
  .logo{width:48px;height:48px}
  #gateway,#miner,#addr,#wpath{font-size:12px;white-space:normal}
  .selectwrap select{font-size:14px}
  .limitsfoot summary .left{flex-wrap:wrap}
  .notice{align-items:flex-start}
  .card.ask,.convo,.turn,.msg,.stack,.reply,.metapills,.metafoot{min-width:0;max-width:100%}
  .convo{margin-left:-18px;margin-right:-18px;max-width:calc(100% + 36px)}
  .bubble{max-width:100%}
  .metafoot{align-items:flex-start}
  .mpill,.mpill.cream{max-width:100%}
  .notice{flex-wrap:wrap}
}
</style></head><body><main>
<svg xmlns="http://www.w3.org/2000/svg" style="display:none">
  <symbol id="i-spark" viewBox="0 0 24 24"><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1"/><path d="M12 8.2 13.1 11 16 12l-2.9 1.1L12 16l-1.1-2.9L8 12l2.9-1z"/></symbol>
  <symbol id="i-chat" viewBox="0 0 24 24"><path d="M21 12a8 8 0 0 1-8 8H7l-4 3V12a8 8 0 1 1 18 0z"/></symbol>
  <symbol id="i-coin" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><path d="M12 8v8M9.5 10.2c.6-.8 1.5-1.2 2.5-1.2 1.4 0 2.5.8 2.5 2s-1.1 2-2.5 2-2.5.8-2.5 2 1.1 2 2.5 2c1 0 1.9-.4 2.5-1.2"/></symbol>
  <symbol id="i-pig" viewBox="0 0 24 24"><path d="M5 13c0-3.3 2.9-6 7-6 1.4 0 2.7.3 3.8.9L18 6.5 19.5 9c.9.8 1.5 1.9 1.5 3.2 0 1-.4 1.9-1 2.6V17a2 2 0 0 1-2 2h-1.2"/><path d="M8 19H7a2 2 0 0 1-2-2v-1.4C4.4 14.8 4 13.9 4 13"/><circle cx="15.2" cy="12.2" r=".7" fill="currentColor" stroke="none"/><path d="M9 10.2c.4-1.4 1.6-2.2 3-2.2"/></symbol>
  <symbol id="i-zap" viewBox="0 0 24 24"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></symbol>
  <symbol id="i-pick" viewBox="0 0 24 24"><path d="m14.2 4.2 5.6 5.6"/><path d="M3.8 20.2 14 10"/><path d="M11.2 4.4c3.2-.2 6.4 1.4 8.4 4.1-3.1.1-5.5 1.2-7.4 3.2L8.4 8.1c1.1-1.9 2-3.4 2.8-3.7z"/></symbol>
  <symbol id="i-copy" viewBox="0 0 24 24"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></symbol>
  <symbol id="i-check" viewBox="0 0 24 24"><path d="m5 12 5 5 9-10"/></symbol>
  <symbol id="i-brain" viewBox="0 0 24 24"><path d="M9 4a3 3 0 0 0-3 3v1a3 3 0 0 0-2 5.2V16a3 3 0 0 0 3 3h1"/><path d="M15 4a3 3 0 0 1 3 3v1a3 3 0 0 1 2 5.2V16a3 3 0 0 1-3 3h-1"/><path d="M9 8h6M9 12h6M12 4v16"/></symbol>
  <symbol id="i-wallet" viewBox="0 0 24 24"><path d="M3 8a2 2 0 0 1 2-2h14v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M3 8h16"/><circle cx="16.5" cy="14" r="1"/></symbol>
  <symbol id="i-ext" viewBox="0 0 24 24"><path d="M14 5h5v5"/><path d="M10 14 19 5"/><path d="M19 13v5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/></symbol>
  <symbol id="i-file" viewBox="0 0 24 24"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></symbol>
  <symbol id="i-bot" viewBox="0 0 24 24"><rect x="5" y="8" width="14" height="10" rx="3"/><path d="M12 8V5"/><circle cx="9.5" cy="13" r=".8" fill="currentColor" stroke="none"/><circle cx="14.5" cy="13" r=".8" fill="currentColor" stroke="none"/><path d="M9 18v2M15 18v2"/></symbol>
  <symbol id="i-len" viewBox="0 0 24 24"><path d="M4 7h16M4 12h10M4 17h13"/></symbol>
  <symbol id="i-set" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M18.4 5.6 17 7M7 17l-1.4 1.4"/></symbol>
  <symbol id="i-send" viewBox="0 0 24 24"><path d="M21 3 10 14"/><path d="M21 3 14.5 21l-4.5-7-7-4.5z"/></symbol>
  <symbol id="i-timer" viewBox="0 0 24 24"><circle cx="12" cy="13" r="8"/><path d="M12 9v4l2.5 1.5M9 3h6"/></symbol>
</svg>
<header class="top">
  <div class="brand">
    <img class="logo" src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAYAAABccqhmAADceklEQVR42ux9dXwU5/b3AIGsxAjZ3eCE+M5OlLgrkgQJhOAUKHW5dZfbW3e3W6Eu0NKWektbnOCFYnXa3pZbuy0VJHLec56Z2R15ZpP+3t/9fOB994/zmbVsdmae832+xwWHxyeEJCQh+f9TQhchJCEJAUBIQhKSEACEJCQhCQFASEISkhAAhCQkIQkBQEhCEpIQAIQkJCEJAUBIQhKSEACEJCQhCQFASEISkhAAhCQkIQkBQEhCEpIQAIQkJCEJAUBIQhKSEACEJCQhCQFASEISkhAAhCQkIQkBQEhCEpIQAIQkJCEJAUBIQhKSEACEJCQhCQFASEISkhAAhCQkIQkBQEhCEpIQAIQkJCEJAUBIQhKSEACEJCQhCQFASEISkhAAhCQkIQkBQEhCEpIQAIQkJCEJAUBIQhKSEACEJCQhCQFASEISkhAAhCQkIQkBQEhCEpIQAIQkJCEACF2EkIQkBAAhCUlIQgAQkpCEJAQAIQlJSEIAEJKQhCQEACEJSUhCABCSY1+kHn3OqUjoeoUA4C+J3S2LwyB2zdHm1nzOI79Or9no71XR/q3ymrx4Jf/faN+z8xa2+h3K+3a3pP8dHvV/Srr/a3er/y/wWfU1u1svvN/i/59u/fno3te9h7/dLZ8bOw/deQV+P/86i6ZrrSpvhHocKKFkCJF+kZ/LIjFxKhIRL7H3VVE/44zH78L3HPHKY4/+fCzvr9u4JiT9NVDO1Wa49oHvlq+NXXMfbcr9cngC3yf/beAe6663unbcgbVi13yH3Si8v1XFLenvr3E9cM7ZbliLpnXl9in33vj/AoBt1ImjnAGoF0kKPHabTzpwYTTKaVJeSb/geTdFd8H4yqkuJFnReN9nIUYQMwCFHmQ4N8qw0JnCekQTQGjPw6Qg2ptOCu6WlTsSFTEKlTN6sCTEDM7Axxns78PjfEKf/qIgRHkFISJdEOypghCe7BbCEqqEPsMnC32H1wj9RuQLtoQEwZEQKzgTnIJzRKzgGD5csA33sffDhjcIYSPqhb6JmYItNVxwpglCJH5nNL49AH+TS2JgEj04k/3v6EEKYMT72PlZKoPhegQAUzIAno97T+2cexJMEXX30WNUbPM91q1fw3XX3iunCigWYGe8Z6bNKwgzs2s2Aoc72O88ShlA4GZKgZ3LvzuITLq9cWxnE7loKS8EyaQ0RsWxvGg92cGtxMNnAlx2wFUCAwDwFpFH9O/s6mt+ZR8kK164C29cDCq4ExWclJQU1pmIu3W6kJCadfqoUaOgrrIApjQWw7yWUjhtdjmcv7ACLj+1Cq49qxZuPr8e7rioHu66pB7uuYykDu5Cuf3iOrjhvDq48m81cPGp1XDWgio4YUY5zGguhqYxhVBRlg++rBzwjPAJvaKSBKFPwlghLLFQsBNAeIU+sV52blGDEJDotxJjMLAErqL4NwBJ99jIMvw7vR8oNTs+W1ei5bU33S+PxL+XFkqnAwBlI7FpGI/DCoDUDUgHAFJQtmt63er3HZUAYFCIvwIAdg4AGN+3ubWUmA8ARuQ3In4wSu6wVF5f0N/NZzec1z2+7gEAhXYZot02XDx9YpUd3ZGMu3qyEOnxCkOTM8uyUBkri3NhUn0uHD+lEC46vhzuPL8Wnrt2HCy/twm2PTkJvn5lKvyyfAa0r58DsHU+wM7jAT4+AeATlE9RPiNZKB/p+d6F8mfwswfXzYHv3pkOe1+aDG1PToA37muEx66th+vPqYTT5pRAS1M+1FTlwqiCUZDiy37TNQJ/a39kHLYkZBZ4jBGFfnGK0vgZgvXOaaL89LpL/xmbxnz77wCAGNwU1Tw3AgBvw+CvSakbczfIGjq6TQCJi/ZGdAvY33qbTA8AyoUKpmQGCmWieG6eycChWlz7y5rCOiwXFecx1yY1mAba34Sv0Q4fNkBkO2p4nIg7v0/wDJeEIcPT43IkL8walwfX4W7++g1j4Itnp0LHe3MB1qJyr0ElXzUDZTp0oXTi446V06F95TQ4vLIVDqEcXEUyDf5EObg6IIfouAaPa1HweHjtdOhow+/YMBNg0yyAzShb8PGHKDvw/+xBkNh+POx/dyasXDQRHrlmNJx/QjmMrs6GpPT0O+MTRCFmqMTALCxWZgd940SmMHw7V9L5Q/z3zyWLWdFFLt03r40gG5aFU7Q7u94RbPPSnJs9qDNWMjlltaw5KCM9agGAQ5WNjhAtlforO6cJMT1mZ5nxNzi5DEAy/2aOuWB3Gx1AFgvB49M4iKSAY8oT/MZpfSDMtlccbfSbbS5U/v5pQnhssuBN9S4/CSn4Q+fVQNu9E+G751vh16Ut8Bvuyn8smwKHXp8Kh9+cCkfeboX2d6dB+/JpcITkfVT8FbjzKwBwBAHhyBp8jIrdTsd1qODrZwSkbSYq+ywmHW3ya12o/F0bUTbJAhtn4fNZ8uPNMijQ+wQU7W2tcGQ9ggt+zzfvzIBX7m6EC08uh/LSLIgbnCz0iU4S+g6QlZacjRGqA9SwDrTXRHvtA05cjTNOwxi0O7vDv6lI1lTebXZcG52aTgvzT/3NDq5vQ+tk1Dv3eL+HyzYNjJq3to9aALBbOS2MSO0JRrNlhOd7/Pk2thlNrRXPzgEro3OQZw/aNTuS/neZmQPvN+ufi0wJmG2Pdj0514jih0WNFIpysuGCmRWw+NKxsOXOifDFwxPg5+eaoR3pPLw5DeCNVuh6rQWOoBx8dQr88WoL/I6P/3xjKhx6C5XwHdzNEQwOvTcdDn+Air+CwACFQGC1BgjWzWDSsX6mAgDy0S8bZFCgY4fyXnvbLJQZcGQD/i0KAQBsQtaxFWU7Pt41G+CjWQgG0+H7d1rgk1cmw7qnJsOj14+DuVOLYURyeqvgGBkhRKUJkYOyhOjBcmTCuGk43ZLOiWvXAIP23gTMATON5gG9lSPQ3lM/kGGntxtMFq3Nz40muIOYQZ7uf4P9WAAAu9GryrkIJjrlUh1fGorHYwSqwml3A+NOznEemXZ3g7/CtBu4LUJ2LslPSU32nPa3GUBH9X/Qc9oBSfGZMy8yDW9CYvjIBG/L3HElcMfJtfDWVWPhi39OhK6lqOyvo1K90gLtS1HRn2+GX5+fBL8uboYDL+Lzl6bAn6+gvDoV/kQmcEgBgMPIBg6/08qYwOEPUEj5VxoBABWfRAWA9YqSb1DYgCoKK+jE12WZKR834uc2yn9DgMBYwHoEnXX4v/HIQOFDZAl70Tz5dD50bZkNu1+aCEvvHAdX/q0WykpyoU/0SNmJGZ0uOBEEKaJAoEjXWAYA1SEq6YBAdQSq98zGVXAzC7AM1bqtIw09Y34+jWPSF3jOAR3t/3TQmneJXDPSYYgE2D3Hgg+Au3uaaZCNZ0O5RL/9b9c4Cq2jAEEAwM234fX0ngMGVgDgMjup7MZQpUfvXDLZlKr3H98X+ntR8VPxebogpmd+2FKZC3cvLIOP75kEsAx30KWoyM+gsj8xCX5+fBL85ylU+Gcnw+/PIe1fjLIEBQHgIALAQWQFfy7D3R9ZAAOBN1EBEQSOEAAgCzj83jSZBaxUZLViAugAIMACZACY4QeAriAA0IkAIAsq+0YyGdCsYILsAAHhMLKAg2tl30JnG4LCRwhmXywA2DYP3rq/CU6dVQAVZTkwIj3zb31iUgXBntI7fACFOTOU6IFoynVQAcBhiDDZTWZhNwDQkzDi/xUA8FmH7v9YAIDjWAUAew9itH5Pbjfe22AXX5fgo3Me+YLaWA4Lp5027MazJ7W0378Atbao1u7j7Cq08/fDv+8Vmy6ExXlxcXuFEQliVWtVLiw+pxZ+frgF4Jmp8Nsj4+GXRyagTIQDjzXDb080w++o/L89jUcEgD8IAJ6fDH8iCPz5AspSVPqXEQAQBP4gEEAzgFjAYT8LwB15OSri+6j4qilATEADAswE0LKAthmKyI9hg2z3M0VXQUCj+B0qEPgBgmS6LBuny0CxQWYIBAxHkB10rG9Fc2EOwI4F8PHLrXDnJXVQXZYBA0ekIwuQhLD+aX5/gVNREuM90jM4xWTU7r6c3bg7JXcEDeGa6b/J19VDkHEY1r2qB7zcEZ7z8eh3ArrNdL8nWVNBQ3AG+mb26FonTujDTD0DGm3mYOCGmROJ7EH+n93vjBSR7otCr5gUYcjQtKjTGopg1ZUN8ON9qNwPToDf/jkBfn9oIgo+RuX/7VGURSiP4WvIAH5/UgaC3xkQTIHfn58iM4EX8MhAoAWZAAqCwEEFBMgUOIQgcIixABkEDq2QfQLsyJyCM2RZS4JUfh3KehIKG06XmYDqGFTMg04WGZghMwW/KWB4jR0V5VdAosMPHvKRGAOQc5FAAVnCLytnwpsPTITW8aMg0p0o9EWwjIjP8CcX8e6X021w9LoDTl6ez8gehOXpxcD0PDzT1nod8jMVtaxU7PFmF9jk9ObqUZwKLAYN3dk91gkX5gssWSdLGG6YnUPz7DzHkFuyzBqze3qwS3TzOW3yDjm3yL4VIpOFkqwsuGF2Fbx/Mdr3NzXC7w9OhPZHmuEg2voH7hsPBx5AITBAIPgNWcABBIEDKhAQCBAbeFIFAdkcYExgCYIAsoE/liIwoElw4GWUZVPgVzQJDpBz8I1W+IOcgsvlqEDXKlQ63P0BFR1wlwdUVNg0nSkjC/eRl59ofpsMAofWTmcU/k9FiNIfWjeN2flH2mTKH9j1Z/iBQFV0/3t+NqCABWMZ02QgIAfijtns/a/ebIE38TosnFEK/eOTBKHviDJiT9GDMlhikcOUMKZhYBaZmXa3Iapj6d3nJI3xQrZuib+W3Rap8UE3JWv90EUV3BLXvDwKTQAjndZQfP/neOmiIsdrL5lSQbmpkm4O23CJXO+qcWf3I7LOXufk5bu1dpykcUSpn5WdViwXP54UP03oFZ0i5IqZcNmUMngDqf6/b58A8PBk6EDl/+WuJvjxzvHwn7tR8e9Fhb9vAvx6PwLAA8QIUPkRCA48IoPAgUUEAIqQSfDMZPiV5NlmPE6C356fBAcRADpfnQLwNpoTK0jB56Jyzccjyqp58Pu7s+DH16fB1y+1wKdLmmEnAsh2/I4P8Ts+xL/ftWQyfIzf8eWrU+E7ZA6/raJQ33EAu4+XE4U+p2Qh/K49s2VbfhuFCJFJrGtleQO0i5MvgfkI1J2/bXrAHFCAgJkCbfrnR9ZNZ3/PgGgP/u5dx8Hupc3w5I1j4PR5FZAmZW0RwhOH9YrxCpGD5IQiuy51V3M//E7C4ABgt/SuS92nErslTmGVFJQF8pzMWnPAZsxv0IQSHYbEt2PCB+Dg2Dr614IAgNvsCDHlzfPAwgoA3N2n6jp4sdxuAMChAQCWuYfv9R7gFYSYVCFxZMaCGeV5sPiUWjhw12Tour8ZDtzeBP++uRF+uK0R/nNHE/yC8isCwa8IAr/cMx5+RSD4lYAAqfCvuAseQJPgwMMEApPgwGOT4FcEgl/xeABB4MhiVHa0n+F13NWXTWORga8fGw87H2iEdXc3wLu3NsJL1zfCY1eMg7vOHwPXnVELl5xYBX+bWw4nTS+D41pKYfbkUphFggB13NQyWIivnza3As47sRL+fmYN3H7xaHjk2gZYfPt4eP3+iSzhZ8uzk+DTZZPhh/emQjuaBrBrHiotykdzWKIQU+j1JDKD6FKVv002H/wAoIADYxBtM5gpQJ87jGBAkQQCGPhiIfy6ZjY8dPVoaBidD3FD6dqmsezCyEGZuiKd7gDA4e6+aI3nfDOGru2Wiij1qE7h/20AsHJaWFUHeszpscESI4IVFlk7IA1VYtxCG+PNk/ieWV4SkSI2lr1HzkKvkJ3qg7uR7u+/aRIcuasZfrixCX66GXf7WybAL7eist/WBP9BMPjl9kb45c4mxgZ+uRuB4B4CAvwMgsAvD8hCZgGBwO+o/H8+3gyHnp4MB5+ZAv9Bc+DbRbhrPzgFVuH3Pn5BHVw5rwxmjSuE4rwsGDI8Nb5vdILACnxsI1Io1MhCjlHpzCzpFe0VaEftFZOuHL2yuRKVJocmnSkCKxgKHz5KcA6Pd8aNFBKTvWdVVuTBfASKa86ugcV4HluXtMK3786En1ei4pLTcAsyhK0omxXzQjUDVN+Bqvx+80EWYhNdm/Bzm2SfAuUYkKlBr8NHc+H792fDRSeXQ1K6eHs4giyFULkFYYa0YtWOdpiySNWkrQCT44Z13WYztbt6kG4dgFbrlctafLpK0aMWALRlncbwjb58VbQoteTFP/k5BP6KLE+w/HoxKABYo7pk8urrqwklUwkp2ftkpzriUoVJedmw4YIJ8PN1KLgD/3zjeCb/IQC4SREGBggCqEA/4+768x34HOUXNAl+uQvlbgKBifAfkvvx+YNoJjw8Af54rBn+fHoafPHPVlh0Th0cNy4fxNTUDbFoK8fEe4UoJcPOv6sgC2LKgmKjNFyXjzkjSXnkxwHp5xL979G59MPPUxpyP0XoMYVD5RoF2b8R4UkT4gYlCTmZ6XDSzGJ45Z5m+Hn1ArTn58sAsHE68/hTfgDZ+7JMZ7t9l99XMF3nL+hQzAfKNuxUMxApp2AzMgoEl1fuaYTS4mwgvwrlUxhThh0WHnlTiI6TPm7nefZNu65FNp8BZHiKzjUzdRW0/JRhu8f3v277/9dMAJtVSM8qRBfEfOA7VCTuxXZYOgGNsXvJkC8uBc8n59iQ6nsspZXs/YgkwZcibby5pQJ2XDAODqDyH7ged/2rG+DHaxvhJ3p8w3j4icDgBlT6m1AIBG6V5efbZPkJWcEPCAjfIzP4Gc2C9oeaAZ6cCv/55xT44IoxcNuCcphTnw95mZmQkJQxI2aQKPSm+Dnt2LiD9+4vsvAZlQSzEBoDBBksIzySv0cAt+FHPC9PXjVtlPMmsECW0ztWlBlDZCpjChTDHzBUEpLSM++kuP7Js4vhsevGwL43kMrvRjD45DhU4GlI76fCn2umMpofMAFmaCII0+WIwkaZCQQiCDJDgO0IAvh8w9PNsHBGCYT3T2DnTtECSqyyB8nQNKejS9zUcmP9SE8zA+09zdpzmzNSg9WLmDYjz1EeBuQCgNGGcZs9q3aPRf201hHIYwxuc+14IEnIxy32sRuTkwx5BEb73m5A/0iWt58hCKgIttgUoaUwD547rhq+vrQRDl83EX64cizsv3Ic/HBVI/xIIHANgsC1CALXoaITGJBJcKPMBn6+ZTz8iPI9gsJPtzTCQTQB4NEp8P2dE+CdC+rhJrTJ540ugKq8XEhOybwxPDZNrrZDKk/K7ozPFKLQHqZ+ACoDiNAquFUDCwOT4UZkPIaQGwM9n8IAfHLJ76AMdi3CYn0skUcIH5nocKUKVDbc3FgE559YBg//oxa2PjsRzYM5AB8fxwqKmPNwLUUSVACYqWcEm2b4nYmdLLEITYK1rXJB0rbZ8NmrU+Hey+ugtmoU9FFAMGZIpqH+g2c/a3d+yVw74O4BC+SlnhuBxy3pU+MNqcC80KXJpOlRL4GjLRXYMnHCx6nIs6I2Fl1ROMU5pmw8Y0GJu2dVWMZKQX0qaeC3UCiqbxwl9XiFYcOkkQvL82HL2Q1w8OqJ8P0lDfDNRQ2w/7JG+P6KRvj3lQ3ww98RAK5qgJ/+gSBwNQLCNU0MDH4kQROBwODP2ydA193N8Psdk2DnVWPhlbNr4e/TyqG+YBTExqNdbkt0U3OPPgPkXT0GFZ71Boj3+U0hXf48rzjrLwKAI0hPBaNfRgUGCtVROi9de1a+3C95uBCekDZ4ZPqg1onFcOel9bB60QT4/j1KBJqN7GAuwNaZLGvQX4xExUcbNcq/URNa3CA7GBkQ0N/vXQAfPDIe5kwphgFDRWRiqTJrie9ZBR67BvGK6O61kXrzms/wa0/+MgB4fBYgJVmu12MjEYjTacVu6vwiKsIHBLtFCicv69DhNocI+Q4V68oqYz223egTcPsUm9gniIkZr1/bWAr7L50E/7msCf51Ie76FzfAvy9Gxb8E5TKSBgQCBIErG2X5OwECHq9CEwDB4Fc0B35B+RbNhD1XNsGyv42FU8cVwZAhKf2FyBRWEkwKTopFO7x/YXOyHu2cPAk751qZmZBk0clI4ufGe7o362RAEGVWMjhDDouSc9GREJvuE7dcfno1bHy2BX5eNVN2HG6bhUCgVBZS+bGq9Btlk6BDEz5UHYeHWS7CVFZv8MOK2XD5GTXgGZom2OK87B6ZK0Aly6QdvakgmU0Hq3Jzj0VVqtG5bHSSc9a53QQ4wSJex0QYUOMI5HT24TUG4Yb8glVpBQEeXnKGyYNrlcln0fknAqVPTIpQ5cuGF+bUw/cXjYcfzkelvwDlokZZLqTHBASKXIoggEBAYPDvy1GukI8/IhD8fO142HN5E9w8rRIKRAliPClCpEcOYdpcstOOV6gULJss2PXU2pw23Tni/1JaeZm83x5O4ZRFzz1dVMTf1EVU6j+oXZlX9j/g68OSfOUzJxfC0rub4Pe2uYzWH0Glbm/TKPyGgLRr6gy0GYddzEGIzGDDbHj+tvGQmOq9tB/+H/bb4kUua7FbVIbauZuQyM/uNDoDLSpKuevJ0wN/gdu6PdnRHwa0oqDG0lpeiWa3yi0GTbbg0jITFTMvBgcnL0GNXNDNJmWMQ9v2vJpSWLNwDHx79jj4+YIm+Pc5DfDdeaj4BAQo+8/HxxcoQKABA2IHzDy4ZBz8fvUE2HvJBPjHhFIo82XCwCE+5qWnMFxYnJxyrGulxYlw8BqCWoamtGW2Gp8KryRal6zl0ppSYvB01KCNOSTmJ5A7HOGii5ZDjpGDfEKyL+vFMTW58PA/6uG3NcgEds6Fg+QoRJrf0Wbe+f3+go0yU+hSjpQ3cHjTbHj/0WYoKMgE6qfgZM7BQJFZT9eusTuVeaOSdDkuDjdvRw/4YbTr29lTFu3R1znYPeKx0RTUKoZqnRIcMAOMHV55jTjUC+708BtnGstBTU0lNSmjTg+HHXj0GYzkWBNwMQ1wpwlX1ZfCnlPHwS/nNsF3SNe/PnMcfHd2I+w/BxX+bFT0c1EQDBgIKPIdyrfnj4P9F4yDQ1dOhB8umwhPz62B5vxcGDZcSiaqz8ph8XcxJ148bycXDYovBg11mRmOpO9A24MWVjIAiCYA4Hu3JT5L4THEeKVTMZ4rmTisdZgzWUhJz3ji5Fkl8P7DTQC75yG1n8GA4NA6pSZhoyajcKMSImS9CGQwIPYA22YwAFnx2ESor8wG6ltI4Ut/b0KPWlcgavovmntC6K+hyOnnaAEAvHti1ZeSYzoYs2bVe8BE22z1aC8Hdlj0BLQEABPKBgMAfftra7orcVOJHR5ftwCg3lwnXnQhVlb+M4vy4atT0YY/bSx8duJo2IfHf50xDv71twb4FuU7lP0IAvuREewnIDgXFf8cGRQOXNQEP6JsOHUM3NJcBblpWSDYR8b1iROVhiCS0n1G5NZSEGV26jrUSBbddS3i4BbVcMELsfiluPxdiA8A/Kaxgc8Q2BELoO7Ccl+EkRHVFdnw0l3j4ccPprH6ANguNxfR0n85N2CmvyqRzIAuBQSObGgF+GQevPdoEzSNzoHIeK8Q1l9uVspam2sB1KoTlDErlNPQ1aFZp07DhuTQrU3JskW+uVhJnzXL7oG/JdoxAwD6tsmWrZFN3XbEnnVisWyTpE8gslt6Vn1BUzjVpBIbc/ilC7HuFOGMwgL49PixsG9+LXy1sB6+OmkMfH0Kyqlj4ZvTxzEg+PaMBib/OpPAAJnBWePgBwSBH1E+xddemFsPE3JzIALNiLABXiFmUIZ/tzcpn0uSxQ8AqkgBcAySM+H0SIbsMZ+pr73DlBX3P7jmQcpk/8p79DsorEjJRb1j0gTXkBTh6rNr4ZNl0+Bg2yw5qWjzLLkByUZl5zf1IpDBgXwFf6yeArDnOPho6RSYPnEUgkA6u+by2tR0nA563oFmJHYLp7bDmCuh8Q84eZGvHlSk/qX7cPSHAYPv4jyqGzQM1YMkDL0JYNHHv7t+BUqThui4FOHSskL4dN5Y+OK4Gti3oB72LRwNX52AgiyAgOCbU0jGykKAcNo4+AYB4avTx8LP546HLSc1whkVxTBwULrQz5XOLZRyGKg9Q3yXlg1Y1E5wqt5MJaRWqas96Wtv2r1EvrllYabxmrjaDT4c+Vw1WaLk/CRnIbKurJwMuPsKNLnWUCLRbCVKIOcIMBbAmpMQM5iGii+LmnF4eF0LMogZ8NmyyTB7SqHMBAakM6DR/z6RW5uv/50itzmJVYt5vaKKlhmCxgzZoHUxx8pgEDtneg2/uaHELRpyaGiP04TGWkeIqOuvZ3Ty6CoGLW6efteVFx9RNwojRcelCldVlsLeuWPg23mj4fO5dfAlHr9cgHI8mgAoXy0cg2AwhoHB1yfhaychSzhxDOxHIPjhrAnw8MQqqEzPBvegTKF3rJc5+GTTJdjvEf9nO4GWlhpDSt3VwhuabugZmTalWnM/jYyju8w4/+/U3EuX8f8r1Jl6J0RT0Y9XcA/3CS0TiqDtGVTonfNZuJDKkhkT2BCoKfALAQACATUo7dw4jfUp/OK1FgYCEQgq1KGYQEA3d8IlmjtSaX5TsMiWeW3pP8MLX2vB3by+tTMhzPfEfrQDgNnm1ttcdpNtFDhx/rgr0bBTagDA4BW37NTq5nWU0e64+LeknJTAghQ0DhfKJSUlsHdOA3y/YBx8OrsOGQAqvkb2IRh8NR9lAQIAgsFn8+vhOwSDX09thM3zxsAlNSWQPiLj/j795QQeanMl565b7yZO5bfo7X2R22zVegqRxCl6MZs4/mvgUrz9PQEAj497na0AgF/IpbmfrsA5a/P42fSjgfJcBHISkllQV1MAj14zBv5om8MSiP5c3QId6w3hQn/UYBrLH6BeBp2smGgW7Hy5BeZMLgSHO505Bqkrk7aOIJBGLGpqC0QOOxK5TW35eSWiqQZG7isp+s/ZaQECdm7U6xgDAD3qdzMEhNcPwBCG6c4E4LVOsu5ApAEFl8hy5ckrPWyg6L6wsAiVHm36OWPg0xn18MVsVPo5qoyBfXNHy3KcLJ/PqYP9C8bC1/PHwCuTq2BhEe42SPcJTCgZJsLD61xjPienW898dBS1hwDgtGp4YgAApxEAemBm2T1W1/mvAkDAj+EMUu1Jn40ZkoGPM3ChpghJ6b7brz+nBr58exoL+7WvmwrtVGyko//T/X0ImMmwXm5ZDruPgy0vtsC0iYUQPiBVyUcIrE1nD9aWVXJVcADQK7VdbXZK98BlBvoescCjGgAsFLj7BWaxI7otcgvc3f3fHrZ4Vna+MJdXGIh24hXFJfDd3Cb4cjru+tNr4csZo2WZhUJAMHuMAgT1/uM3CACf4esPjSmHgiQJesekCDaXJETHZ2gceQEHpLrD2zWeZX1FG6dfnIff9NQIss4emhXOnpgdHl+PX7e7e+6vMQKA08MHChUsiGGQg5D+tm//RGFBayHse2M6qxCEjZQ8JItq/7MEoQ2yjwCUPIFDaxAEPp4PG5+dDHXVudBvQJoQPkD0m2POHjSH5Z+vfoydQ5ns1BP/gfX9MHY8OobmAjgM1J6XuOK3r1yif7HbXKJpZ3bq6JMhGcJtVnQeu9D+rwDtVTr9otKTON1eQYhKEk7NzYc9U8fAZy218PnUWvhiGtr90+plmY4yQyMzkRnMqkfFr4dvFzTANeVFMCQ+Ndzm9sq+hG77H4pcZmRupCL6gcKyL52fwlv9T72DMfBY0gAOh435/RXdnIPHZ+EgE7mOzmBTmP33TaHPNk3WqNo0o090gjB+TDZ88+4cFiFoV9qTEQvoVHoRdrBGprMYAHSxaAGCxPqp0LV7PnywaDIMH5k0Ljw2XQEfkesMtBzNxdmxrf7W6OPQmhVOt/7eGfXGoRkXd4wkAkl8FPOI1im7/pMLDANRF4yTG1sWdTanuoNYpfjybpragYXi6xTq6x2bJoxLzYLXR1fAt6j8eydVw6dTauAzAoFWFHZERjCtlgHBPpRPERz2IQB8M68Brq0ogaQhvhm9cUGFK+fgNIGg1MNmpNpsPVV5JH4or7uwnMs6+qL7jMvqeyTTyCp+ZxqpBw1ZA7scL6eBn8FpAEG3l92z3qxrcLJQU5kFq5+YIocIUfkPtwUakcq9BGaxPoedm9TeBNNY/8GOLbNh2b0TICE5/TghOpXVKwQFY8uIl2iKGHTLoFzWpe/8oSVGhnEspAIbkN+uzWpyG8JbGgDQJ2OI5nRINTVXwzLUJBl92qQ5qcdh+P9qp14CAGmI+OZTqMSfj6+CPU2V8PGEKvhkEgJAMyo+AoEsqPwIDsQGPsbjd7PGwOczx8I/ykogcYg0oTeLM2dociBEfbjJZXR4iha7h6i3H/HIJufEiwavvqgLNQUy9zTnqus7L5quo9YZp+3VGGADnLZUupbsPl2EQHfNlYUewTL/AvkMOqeY3x+gXQOi33kc+N1ewcZEZB2X6HqQc5USh0pKcuDNBycBbJvDQoNsmpGSKShXFiI40GNiB9RpaO1UBIHpLKx4/9/rgSoVaSJTzBCJc51Ew8RmkZO1Z7yeBrPV5bMMM9q1/hePRhc8HP+Z51ioBXCLfADQhFpMAGBE0WD50JbJGtZZhTpapfn/5JijPv1D4tPCbs3Lh124+3/RUAk7G6vg4yYEgPE18OkEBAFkA58118DnBAaT6+DTybWwf9po+KR1DNxQXgaDcHH3GSD6x0Yb00S1QyDsJgAQuQDgV2ZlohBV0hFYOeIlg20q6QDAYQQA1cnnFoMDgMHLbOdFHzw+7ufsroCy65iM0rKLmqOSOOOlILF3zvUwAYDSN09ZD1QKzZqx9BsplpXmwZsPTYaurWq+wKwAEGxUEogU/0A7m2BEXYqmwBH8zIULS6G/O0XoxwDca7gfosmO56Xt2oNkcZoAwGMBAG4rAOD4wI6pcuCeTu1RQ4aeIA0aPd3PHrRzElKMlJR2ot548Qe404WF3izYOaYSPh9bCR8hCOxpqIa9KB83oiAjIPlkfDV8QmCAsm9SHTKBMXBTaQnEe9Rpt3pKa/f4TFOOjOm1dg+vhbqoK9qhhh99lVh4ZLwcqjT1rtcwL6elb0S0dLzadbP3LKipAXDsPZy1QL/XM0ISXMPwXGK9/CIaN0cB/MoSeC3wXFu4I0cJqEFKUXEuLH+0BVnAHNZjIAAA6rQj2QQgYQ7DDVORFUyGT5Y1w/xpJdArIgm/z2s9mbcHDXB5g3GtHHvdRrZMJcLHSDmwPcgoJbtVpxNO9h4vp8A6q0+0nEdgBAYqg41ku3+qMCElCzaPRZt/TAXsRuXfhUCwG2UPgsGehioEgoB8rDCDz5pHwxX55PDz9tK1GNd1GOLNnBd150W/I5wAxP848Jw+GzFYYi23RqaJF113bh0kpaXfLNiTHFGDMkyRE7tu0hJ/zoJ5Ko2+H4Nd159BMox0s6h7d1n4GVTmEp6QdsGp1XD5mdXgiEuWGQz7XjHQOUrzf23K+fPGfPNq6G0K86GcASooyi/IhvXPTGWtybs2TZenEPkjBK2sPyHrUdgmy8G1LQC7ZsE7DzZAQWEW2NxyT0RnvGHH5oRf+SLyC7Q4zk4duHEnX0uW48uPqbbgliWj7p6UREr8Om3uTseh/5wBnWT7U3VfaUImPFdejrS/BgGgCnaNrZAVf4wiYwOyCwFiLx63N9bCqdIo3PnThb4u0TScJOhuyEkesSkMghQ/XH2MdDd6iI/taqnetGXP3lgFO19ogIzMdBD6JqfGDM4M4mkP1pXZwEY0A0uNoUZTY4pu+jc6tenLLtkcoqiO0G9E/m0XlcPPq8bD9WcXgC0uiWX3UW9/m0vU+zs81o0z7Jb1CJK/9yGxpV5RqUIRKvLm51qY0+/wmimKsk9FAJCFIgEkHRta4Qi9t7EVDm2bDc/d2gQxg1LY74sYJBmq8vhFVtYp5pKeVfVkkhDPEeqROOXsx4AJYDcUgdg95lFL/t0+XhY1zGXuz88f56xPNpE9xH5Hit+fIOoucLhyUwfGpws35hfDvqZ62FVfyQBgz1hFSPlHVzJGsLu+HHbUVcCX+Dqxg8uyC8DjQZu2f6p/eKXNH8KR9PTfUHWoHWOtMhFVAbWKSLuPEJUiDB+ZWn37eaPgyLp6+OrVMSBKafuFfkkjY1WPtX9CjRjwARgqKpkiekRdfFq7gG2aXdcSANyGwi6PaPLqa9Np5dJVZfIxMoCbzivCXXYcfP9mOVxwfC70jUkQekekMKebjcKwvDbZyn23ebqb1ScJ6q4dOTBD6BPrZVOYGutzkdpPBdg7G35fOQkVv4WBQPv6FiaMCTCn4DQ4tAbBYvds+OmDGbBwVglEDhRZ9WBkvGQ5N9JyHfqvs7ahqKi59kYHJ78hid6UkDRZmIackKMZAHT15x69varrv64AgP3/GgBEPgBobg61vrYPSBdOzcyHttHVsK+h1g8Ae8dUK0cFAFDxP6othz21ZfDF6Cp4prQMEjxphWFx6XJs3KXmL3jNO72pCQenC6wWAFxyQgoxAOq2G+VJEa48NQ9+eLsCYD0ykyV1kOpNfVXol5jaf3BgApHJCWgsqVYBwMMHAP9rniB0223chRS/hzFRSwMADhUAkAHcfF4xKl0twNpi+PebVTCtyQf9okYKYdFpjAnwR3RzAMBjnS9hU+YykIlB/QYEZ4Lz9ONKYN+7CALbcKdfN0XZ+RUA2DDNDwAdlB+AbKB98wzYsqQVUn0Zy6m3IDVadVgBQLAuTB7RUCKtBwCbJkXYzpsibAoLGgbPHtUAYEyD9Fh0S7Hoz2/ZXcYQ4uu+hFM01NPLve5JWQuG+uDtmir4Fnf/HXWo/KNp169iyv8xKj7JXgSFPbUVsBMBYB8ygdfKSqExORvC49Lkgh6NB9do99mDUjZ+cQddJ/LyCzHpQtTAdOH02aPg86WVSGOroH0l/qYXayHNm7pc6JuYyVJjPZzMMY9h5gJvLJrHxy9ScQe7B+ZqThsv/VV7vePlDkpC3+E1t56PDGDjaOhYXQxda8ph1+IqaG7IhL6RiXhPvOY6EV5jmW4cb/qJ0yIr9ukXmyCcNa8IDqyhlGDyC0xlTICZAhtamcgAMJ3NOezaMRuObJoD559QDv2HpAt9YrycWYTBi53sHuskNYe2yYfVUNtguQe6vJqjOA8guK1jLlPlNYvgTWW1c/LR7UYKanGzIikcFZsuDIr3Cg8UlcKuuir4tI52eVR2fLy3HpW/vloRAgDcdZEBfIyyAcHiNCkPwvqnKH3uAmEvfQNNybo5iW4GoajzSZDyU1MMUv7I+FThlBnZ8N1r1QCba+DQinKAdfibltZBupi6SeibJPYfnMEfZxak3sJ/7bUtrXkNWjxS930Wg81s0ICGHwAuLAHYMg4OryyDzjUIamsr4MNnKmBqUyYIzpF9A5mGhuk+JiYiWpdzK8yD9VFUrjHV/8cneIUrTy+VW4lvoQpBAoJWJSdAHUIiFxJ1bZrGHIc05WhMXQ5QeDGarnW36eSirl2agzOnQl83IZryZbizCv8nvrOjJgwYNGe9BzXpmvLMnowaC+ZoUz3u0bjbTE7MhM3VFfA5Kv5HeNxTUwF7a3GHRRD4uK5SkSrGAHbh430NdXB5diHEudIZg7BrcvjtmnTanjTs1DvaAkk0MUMz2HANz7AU4arT8+Ffr8o7f+faSmhfRSaADABpvrT11GZbBQDztRC5WZamabkWtRPOIF2CjDH/QJKWxA0FOv1OwOElt19UBrC1EY6srIAOBAAGAusrGQjMac4FSuZh5deDMzTdi6QgDUi0nXkMjl8NCDgHypWEYmbmb288MAEOUyRgixwR6FK6DQemF8tmQOdGOUnotXsaoaQoF3pFJPsnLfUk5Gd3B2s4a+7w6/Tor7uj2/Tjo5wBdEuXVOdIdzF7w5inns5S1xdjyAsjinb/mBQha4hv93O4+++mGv+qChkAUPbWVMhKr+z4e2qr4LPRNbBvXB08XFgGmUMytwj9vaywh1cDbmYDhv5tOtqs7/nGxoc7UoUUr/jsnRcWwPdvonJsqkJFqYAjuPt3rlEA4EUEADFtJQGA2nffHLsXTXnj2tJVm0Z4swCc7uApxXaNOEyhK0mX3UjNOJlJEz581O0XI4vZ2oQMgACgCg6vroKutQRy1bDnhVo4cz4160gTevUXBTnCoZ/Vx1cA0ZAq7dPUlMjXmlqoU9lvGDK/qopc+IKKhz6izsNTGQB0KkNJ1fJhihaQeXB43RQ4tHU23HpxLUS7U4KaAZYxf24U5a8BgPUa/38MALprc/0/BQA104oucNSAVOHE1Gz4pK4adlWWwc7KctiNys+EWEBNJZM9KB+j7f8ZmgKra2uhJiEb+g3Av4/PZHZ/T6vgrGPFShpyvMQWJ2XIjUwVz3ng8mI4tLoWoK0SDn9QhnY/Kgvu/l2ryxkA7H2RTIC0jXIYsDsACDjP7G7JtPvbLBJd7Nw8fT0gW3cD0hewEAAwEyB8RMbtF+E5bG5SGEA1dK6rgiOrqxgbgC318OPycXD+iciyhlEYz8tmIDjdwQDA3PvAwcnEo/9PTsbeaFqF9U8VLjujFn5aMYONNj+yDnf79QQA0+S8gHWKoIlAfQbgoxnIupphZnMJmn5pQr8BIr99Wzfj7vxOWt519ZgnL/V8jR/NxUC88UY9caK4LDqvGJog6Nsv6fuyae1Rm5IGSzH/msRsWFJMO3857KmSFX+PBgAYE0DZhfJVfRVsQ7v/dLEAXBRacsksImhZs+bcndrcBd6ILWVh9IpOR9qfKjz091I4uLIWKT/u+h9UQOdqlFUyAAABACrMnhdrFR9AcqrfBDAOnXAbZ8kZxpr1oL36X5p/p0nk8tvxmmtgZ1GAhKzbLkQTYHMjdKzA8yIAWEtSBe1rZOnC8zu4rgHOXVgADlcKG2TqdPWwk5PF+tI6BeXPZQgxg1KF529vgo7d8+DQmqksI7CTugZRdGCdIkqOwMFVk9mcgtfunQiRyALCYrz+VGadshrNKWNXKkOuhNOquxCnUCpYMtvRnQnYgznpDovx3Q5DQg/Xm90NFdN6quVc9CTh/IwC+HJcPeysVnf+Smb/y1KJz+XXdyFAfFZfA8+VV8Ewt9dNOf4RHilIbbzo3xm7GwvtHy6CO0mvyHQhbphXuP5vBfDLO0SHK6FjJSl8JZMuBIEuFQCQAexGqpwmpqyhPABiAFajpc3ec9EUMXBydxwpqL8lqJ3q0WeuqY5E5gMIT0i7lXwAWxoUE6AaYE0NmgA1yARkNsDMgfVVsP+dMXDa3AIQ7InRTo/IbYlleW01999maqSiRFiQbc2aUgbbl0yGrk2tTOHlzEBS/pbA8zYaYErtx2bBZ69MgcbR+UD3rK/KAjyBdG/exGlu92aX0ujVnSGXYHNMXXs3DWO4A1uO1lRgc2GIaK0UqgdXU8FmMxYSdVfS6vEZasdFf6ZZ5mDfpscKimH/2FrYWSPb/Hu0ojCBHZUV8E1dDbyKTKF2RAbQ76C8gQhjpyKuk01fpmuipcpviRlMlNQrRA1ME86ckw0/vYUKsQF3QlT0Tqbw8u7fRSCwqlIBgCrYtaQGUsXUtwM+AH49hZnWiz1u1KFvi+XrfuqQh091/YlPzAmYkHXrhaUMAMgE6FxNAICiHpEBkDC2s7kGdj5XBTMm5oLgTGI1EKwJiEu0vvecORTcJq9KvkVEXIpw47nVbHbAoTXNqPAt8q5Pyr+uVa4VaGtlg0u7NlOS0HR44sZGcCFY93KmsmGoxtkSfNFnhQacp5Juw7AHc+B2Fxk4uqsBDSEOl7noxR+35QBAt80ZPHxGoQIAjfDqi1QyLDZFuCCzALbgjv+JovB7mee/gsX5VTDYRUfc/TdXVMLffHkQHpvq7/fu4P4GY1ptILxpLhWVrwHFpoWINPxtKcIZs7Ph85fKmfKTw699Zbmy6ytHBACtCbDrhRqDE5DflDKYB9/a3OL3Dwi22zp4AGCKAqgmQKnfBOhaXaUAQJUMAuQQJH/AKgLBCuYD2fJUOUwelwWUDdknRi72YWDuCdZo1Lq7sdr7gUqS6fpVV+ZB21MT8X81Q2dbCxxeq9n9FQBgacJUJ7BtBnz7zjQoLMiAPlGpgmOgZJgNEKyHn2basDZNmtOyzc514JpzIY76uQDcmmfuHEBRl7ih3iR+yfBfAwD1ZlBO93B3asqSohL4V3017ECav1cDAB9rAICYAdn+d+QUQMog36l9g3bysYqz628oS1FlDj/yRvvY5NqBCWlh587Lgk+WlLId78iKMqT+qPRrVNu/nLEAAoF2PwBUIwCQCZC+QgcAFrZkj4Z/uLpv025pvnksnF3aRCAdAAR8AEzxV1VrTJ0qPG9ZDq9E0FtHjKcctjxRDk31mdAbQaBXVDobQW73BG/F3R0AyOaAJMR40oQTphewYSOwcSocoXqBda0mADjEAEDuNXjdWZUwMMEn9IlKkzsKe3ymSU18Z7A1APCYmrHzzzEHANYOGZHrDedWUmmzurhTWfkeYvU7IvAC9orDReNKExam5cKa0lL4sloJ+9XKys9i/8zzHwCBTbVVMDklG4ToFOb0syxCMTTIsAc7Z7I/40Sk/anCkJEp6TeeNQp+fgsXeVsF/PkeKj8qPFN8vwSed5CCKGFAAoBUX/p7Qr+UwVofQHczD3j0Uu4ALOmus407EotTjOW2SG4xOT2NANCAAEDsBpV/FYFApSKy8nfgYzpf2U+A12dtGWx+shwmjUFTrH8ySyvWOj2NLc8dnJmTPBOAogI0ap0GiL589wTWFwA20W6vAAALBcogwNqHbWhBoGiBj5e1QFUFJQclplKUwlj1qXdKGsxBTkjb37vBFaSNGGeIyn+jNPi/Vg3YE8cYL3TGPVGNx98epAOt2uhDQIUb5kod8nxxGfPu764qYx7+PTUBACDZXVMOn+HzT+oq4R/ZBZA4OGN8b5dPdvzpdjfJkOko6UOaHGAixaIYshCRIgwdmZz3xNXF8NtyVIY1JXB4haz8XSYAqGCx/w6FAahhQMYAKBEoPNkdPSTDosxXCmrD263mKBo7+/IiOpySZ4fVAFg1EsEAYKQomwDjAgyAsQBFaPdfo4DAajIDKqGd2BCCQOdaBO5l1XDa7FHQNzZRGY3OmcZjmAil78cQAEEVkOkzfXB9ZGZ54ZNlCAA7ZzMzgGUHbpjmzwlobyPlnyInB300G849oQTsrhTWhMQfv7eIdOmus0vfHCR4E1ZjBE0yjCa3mm51FAOA0TNvs5zGwh8S0l3xhbayjn5DGKIqZf21JmbB1qoK+ByV/iO073crcX7V+UfKLwNAJbLxGqgckQV92OQYw85u8L52R7HV86QF2yfaKySmZVx16wUF8PtyVIAN5aj4Zczm71SUX6X8XcrjzjUqA6hgufPkBNz5Qp3CAJKHs4w5l+ivpAssQMk0Y8440NPO7cgTpITaWAvAK13ljrEOMADmBGQMoII5/IgFyLRfzgpsXyPv/pQXoAr5AzrXko+kEj5dWgFnzssHYlLMEz9Q0jtde5grYvNHYRCU0aywu9OFGy4cDT+83wqdW+RBIrLyT2Upw5QwRMd2ZAGwdSq8dd8YKC8fBX36i/45gN13SuYltwWZMBSsNkB1Oh/t5cBm+19vAgTKXzVtnvxVUtrFJHIVT9ssQlZ8n7+clU3yjUkTpCEZbz1TTLH9SvgEbX8W/lNCfirt34Wv0XsEDvcWlMHwwRlJwgAvG9Tp8EiWhT32HgIdeYwFe7pQUJQNqx7Bxb+unO1sh0n5V8vOvk5F8TvVFNk1FbI/QGEBXasNABCeMiBqEP7fgZlCVFLpcMeQUYE+hNoEK2NnHbfP+l54RG52IKvQdEuGycKcZqsePgCE65yADSyzUbb5OQBAkYC1JJWy4GtHVlXJ5kBbNTx5fTmygHSBlI/mLAQDAMtGMO5AEhQrDMPvELOkQxuebgb4Yj78uWaqXDKslA4z5VeeH143GX5tmw3nnVjNagT8OQHGab9uUdcBWJsRqppeugiSR9T3VzRUy5obsB4jAGAzAgBbUHiS1CeficQWWLimq4vaFcfm0Y+2sru1mW2ax1oAUOk/fmcYAsDklFzYO24MfFxbDXtQyffUlPsTflQGsAMV/6u6KtxkyqEpKQui6fe4Jc1gzf8NAPAK+YVZ8P6DpUzxqRCmY7UMBF2rAzu9uvMxm98IAOsQABYrPgBbiiNqkMgAIDZr3P7BYxZCTFrVCf0iRwqO+IygFXpaAHAYASDeokeAp4cAYHLOmQGgnVKbVcVXgYASg0j58dixtjoAAGtVk4CyBqvhUTSf+sam6QHAYuaknbPra9ehuhb7UWOYiETh4esb4cguSg6aIpcLq70DNPInsgH4/AR48JoGcMYms6Qgu4u/8Wlb0Juc1dr+Csp19hdqUcgTz43EQRKf0c1Q26MWAAIe/kBMPl2g0FrfmEQm/aJRYlOE8DivclOkAABob5SfMRhvquj/fu37FLcfPNAnXJ5dBPsa6+GT+mqW4092PwGAmv67S9n5P6urhhdKymCoOz2yD3WCsayS636wptEEoJ2aGEAhAsDKh8qYQhMAdGpoPgOANbKobKBLYQF+JyACwEcIACli+lKZAciFNjG++ucyL3oIEqaeDzZPpv+6aMdsBfu9umYk2jwKFQDcnHp8D//amBqKahqCMBNgU4OSCagCQKUBAFQGoMgaOV24i0yGtTXw2DXF0A8BoHd/r2KiSRbrzcdhmj7delQbi1JyEJlos1pKYeeSiQhSRPtblJ4BSlagUjp8aP106No9F1YsaobyCupsJLL5kSZTgHftDbMr7bq8FUnuAkX6MSCV6QQTfGwbkGaqcP1vdAb6L5sAYsDmJxsOTy6sfxI7UusrWfFlIVT270Tai+cSDf4D8023KRdfiPUKtYnZ8FJpKXw2uoqV9lJzjz1U3suaeyhhPwSAz5AVrCkvg9N9oyACf0sf/H2RHs58vW4m6BoVwqYUpEQNlBlAYVEWrH6kjO38ZAaQc88PAhqRd385PAZrAjsktNXBR0vq/QBApcO0YGKk+pekSxZB3i2vw9DxZ0A/l3HIpZY1iaaQkrE4SN+XUdJQZpFbdsyNwmi+w6Y0BLmVRQHGw+EVuMOvrkGpZgreqYjMflQGIAuddztK11pKFa6Gx6+VGUDv/nIBlakLkaHFuY1TfGX3mEGCviNuWLpw7+V4nXfPZIVALDOQOQGVMWMbp8ORDTNYSTF1Dbr6nHoIi5WHjLJZj8F8WRbl0oHrL6991g7O5cX7moabGHWA9rLnNrdo2Zb9qM4EZF1ykKbaBqQLfaMShWix/rGRMy8H8aJFIF35LIiXPAGJC6+DuJJW6BefiYCQKtgHZckAQJN1DKERdWS3TdPj3niT6UYI0cnCqWIuq+/fWV3GavqZ8tfLIcDdivNvO+7++8fUwHNFJeAdmH4v+SPCXeYcbDtvKGQQJ6b6O8PdSo0/AkARAsAaBADm8FtbLju4yOZXGACz+5WwX4ey43WsqYEja+rwc3UIAGMQAMZCspj+DDkBowb6GHOK8dU9Jl26CAofWQfJp90OUb76p9luEpeuS4sNhFTNbMZmoPY2d3eMR7LOEdAoGHXmCVfKgW+9EIFvy0Q4vKoW2tfWybKmlil4O1N8BQzWKnUCCiPoXFUlZ0TiZ564Ri7KoYpBFQB65nA25qKofRcVk5HuUVhC1dwphfDTymmy1585Amf4S4U7lMrBQ2tboWvvfHjvkUkQ5R4h9ImVW51rp1oZK0N5E6vsCtul9U7jyfqhjsRmN8KIaRdB8ul3QdJZ90LSCTfB4HEnQ/jgXPa+Y2AW/l3GsVELwBYA2jB9yS4dmieMmHYxSNe9AnlPbIfiV7+D8vcOQMmbP0L+Uzsh+64PIOWU24Hs2bDoBFw0qcw7a3ela4Zc6EtRjRRPrfyy48KPRmZxjTQKvqqphC3lpbC9UlZ2SgLaQYpfTc/LYGtlKXyM9P/q7AIgNmLziIZCIh7NVbsRSfpohctsosgAgApg8/YqKs6GtY+WawCAEn8qmTAqvFa2gTtpd0TF6FiLgorfsbYeutbXIwCMhR1LxkGyN30RiwIgANgQAPr76hdLlz4O+Y+sh5Sz74XYURMgAACSznyyBTVl1B1ffx786A3/NQfH1pUZAALARXjeWyfB4dV4TutGQztKx1o84vm1r6lXzreaKTooJgGTVZWsHqJTAYC+/VNZu7RIzXwB7QRfNa1caxbozRe183DAtHEOFNnQ0Zz8HHjl7kZoVzsEraPZAbIcWS93F/5tZQt07ZoFH780CeoqMoD+R9842ZFnM7EuSdfh2s+2VMc2FZlFJQmRKRU1SXP/ATk3vwl5i7ZCwZIvoPDlbyD/ub2Qc+8a8F3+DMQVToVwMgc0IHZ0AwC7+YhaQ3KFIS0XQv7Tu6H0/d+hfOVBKHpxH+Qu2gYFiz+B8nd/hbIVB6Fk2beQcubdYB+ShYs3GRd3qn9mn3+H5Qyf0AIAdeglFlE/IgNeLyiGn6srYR/K1zVV8HVdJXyDpsA3o6vhX2Oq4RuUH8bVwPKKCpiUkgu9UJnCLXZGO6eXnz6VUwsAos43Qc0lBVt670I/AJTLAMDSfRWajzte+1p5Z+xEZehcSwqBj1FBSKANZWMDAkCDAgApg/0AkDFmfeblT0HhojZIOesuiM1u+JNdD3yvxwDgUXek/xYAoAlwURXAthYEgLHQuW4sgsAYJvS4c+0YBnTy+dcwEOhUwIAAgCVKrQ0AQG9jmy6XIc1cUUTTuRgUUTtXwBZPQ1y9wilz0VT5aAHADhonNg1Zy3RZNuPjzbj7b2jF51Pgz7VT4NmbG8E9TGTZnWpfw6AAoG0CixSf9MM+ZJQwcu7VUPbCF1CFulG16iAUv/IvKMTnpW/9AJWrjkDV+39CxjUvI7iPh76RI45uAPDXmscjujmGxQ9qOBlGPbIFcl/+DvJe+hpy/7kBvOf8ExJmXAapSFlz71kFuc9/CqPe+g9kP7oVhjWfBcwGik6UF6Wf8kscp07ABGDtnxAswhAlZ6XmwBIEgPdLSuGd4jJYXlIG75ThY2QD75aVw3vlFfAeKv6G2mq4MqcIRg7OqKXvD/dwIhc6CilywUfnWGKmi9f/uyMIAOxpzAewFk0A5tFnXX6U9FdGf2uYwncwxR+tKAYqPynJ2nEA68ciADTCjhca0QTwPk0AQL4FAoDYzLF7s656Foqf3Ayp594HsblNYPcDgM/k4DMP2tTuTDzRAlswEBDNERm/CYAAcDHu7B9Si+4mPK8mPMcGFBkMOhUw6GCsQAE/ZEGMDbHkoEoZAK5FAIgxA4DdNHWK7x+yPj+5ExFVWRYV5cL+9+fB4Q0z4c/VrfDnmlYWGvxjzRT4Y9Vk+H31FDiwYhK0Izh88cZM8Eq+z3ohe4ikJibarte8GYeugMO134BkISxyuDB80t8g/+HNUIRsuOjFLyDv3lXgvXARpJx+N2ResxQKn9oF+Uv24Ub5GwL8fSC3jU+X8z+O6tmAeIP6oN2feMptUI47f97Sb6Dw2T0woOo46BOTwmwfCrf1z5kAWXevhPy3f2EAkXPDMrANzBT6RoxgNo/NP2aLEl8ylE4voinHwE+78cIMGyi6MwaLKzIHeTeSZAzyrpAGeV+XhnjfyhjiXUWvZQ1M3zVqsAgj4kWvnKUlWTr97D3IaOTXOag+AAKATGQAsgcc1tcg7a3BRU1CPQBkWiwrPsp6VTFISRrRBGgE2DABAWACpIjeF2mhkg+ArsUAtBtzrn0BSp/ZAekX/JOZAOz36BiAtoGnfJ42ZYcyKoTdpOAiP4HLZVHRaQizyVGAYcW3XlqHu+psOLJ2AtrWE5FWT4AOPK+O9ePwHMf5AaFj/WhZyCwgcwFBQK4erIUnrynlMwBOIw0bZ6e3BWEyLDEoEtdOctboK8+qg2duaYTnb2mAp24cB0/fOBqeuqEenrq+jh0fv64OXri9ERbdMAFGFeSx5CSWlRgv6eL2TrfkHwevRgGYk89N0bBkoW90kiBd9hRjwQWoH3l3fwCR0rjNYf2p9Rzep6GFwtApF6LefAKl7/0BWXe8B0NGLwTbADRX49Lk7sdHHQDESwFUTa2aI175HFSt7YT8xZ9DMqKac3i+0Mc+JIMWaN+I4ULfyAQh+aQbYRQiXTFeiOIntkOkt+628P54goNyBKcnCy9iJkt0CSioaAij6MOAsjPPy7rNqsLMA1ba62UFQn5xyd5663p4iVvmaefl/Ou80T4DAGTJAIBKD+vJ+VXHFL9zXT3b7dniR0XoRIXoamtg0skUZAI+noh0dDJsf7EZqG1YAABEwZU7HvJufgUqluwB8eJHIC5/ErCdmByw8ZLlpKZuxVgW7OJ34jF2d6LMR2e8ugNmKAAwfNStl6AZs+M4PB/qz9+syESUJgUIxisgME65FopZQCDAOgjVoQmAAICbBw8AeHX0jm7Dt/oIFbEV+u2uERkIBJn1w1MzZgxLyWgYlizVDkuSytkRZWiSlDc8JXPKsJSspv5DJX+BEcXsnbyYvTaRyuVjXn6SGLH2zoxb3obytV2Q/cAGGNJ4GlD5cxjqBJtW7RgR7RheJGRf8xIUL/sOSl/6CtJOu4OBIDnWnWp7uqOLAUhM+cgB5i6eBlk3vgY16zqgePGn4B59EjgGZssXgtpFxaUxKuSpmgXSzW9B1bouKHl2NzjT62/v40xEBpAjRAwehRc2WwEAi/Rfj57ShusKXCTluaQLN8r2ruRnGLwCJX1xi2bisMUoKJtL1Gc1Kq2pBVtaWHFxFqx7tIrRW2irx51wNFP8LsUO7iLlX0dKT8rfCJ2443e0IdVsm4y7/2QWn96xtAVNAN9TOgDInwAFd7wBNa9+DhlXPAGuwmYTA+Db7Ipt6lKcp25+EY3DqlutJqqgKhApD3XhpcXLTCH8//2UKMAtl4xB23o+a8lNrbk728jTPhmFgGACk04GAqp5IJsE5CAk/0gnsoInryljAEBRAEoFtvPSlT2S6TyCUX99XoDc+4FShAVnGuvTSA1FZUnTi0M+UhhQ60R1GLow2f2NQyjxDTeywblyrgveH1fJNPDd/j6UrwPIuOlNsA/Nl523lAA0OFvOkcG/Gzn3H2gK7ITRqw5C5uXPQm/8n+FHPQDgxXQVt0LmDa/KAIB2fvzok4EUjn68Y3AWO9mwmERhUN0CyEX6U40nWLr4Exgx80qIEce+Gz7AJ/SJHCnI3k8lg1CzqI32q1WveruhiaQ+L/t/DwD8NI8DAEUEAItqmI1PHv0ja2WaD4riA+6CXbgbdpIi4M7YuaEZpYUNr4RNLcwRtWNpKyT7fEv0ADAJCu95F+re+Ray/vEMAsBkPwDYPJKlQ08LAPYeAoC2vZYxIYsUhzonRQ9KF4pKckHKyQGarCMDwLCqWy5FANi5kE3lZY04N7YqrbmpT/9kBnad6ycyxtOxvsnPBNqVSEEXmkVPXlcRAIBBkrlQjFMhavsLAKDeN7pnlGhFoUYSeqxKpEbouS5qpMmz8Oe10O9hmX3Zgg0BgPoS9nYm9HIOKxRGTLsUsh/cCGVrOkC64XUIx7XIEn8GZsoAMIAAAM2SqRdBwaJtMGbNEcj6+2Lojed/FAOATD/pYlB4Q0TEqsQTzEcASD79HohMKh3Wxzl0YD/KCIxOFuxD8gTxvIehfOmXUPrad1D+xn4ofe5j8F30OLhrFkBEWvVJEcPy5Qyp/snyzsaZGNRdlp7RiWfjxrYli6SfbvoSuPV967WfVQGARQEeq2U7GwFA+1plx2c2/gRZ8TdMYpNqaXekElQ2yGIjeZ+nA2ydDduXzoAUUfT7AMjccOVNgqIHV0L9Bz9D1nWLIa5oMtiUrEs/WGpGS2kbidrdkuVcAd5gFa0PwEi9+8b5hNihPmHB9EK4/++jobmpBKjxSbgfABDsdp4ER9qUUd2b8EjC4uutrCkHMwsQBIgJyGygEa+TbAp04TV74voKCGMAoM7tM7Qj06UlS3p/hCEsqDXbVOXXj2wP0oPCWLFqABC73xksr1FioP1i0wXK1HQkFAv9cybBiOmXQc6t70DB4s+gaPnvkHnvOnAVTwdbbJrQN2qkQPrRxzks1jFslJB+wSIWGix//XsQz/snc4TaWP5BxlGcCERRgIgEIfGEm6D0rZ8h98WvoeBZ3N2nXwoO8gOQjZ9Qak+cfx0UPLMbP/MTFL/8NZS8+q1fSl/aB6PufI9drMiU8hKayCN7P6VubFrrKcEm2s51CnHm1rs0oT4XrzGJxGUeKgCUIACse6wO2tHGhw24sNfLu32Hf7eXlR5ISPE3TYNOVPyOzbOga8tsgG3HwfaXZ0OKz/cqA4BBGQoATISiR9qgfv1ByLr5FYhD1sUWJLIr0+APnRMwAAJcpdYCgHbykcuny3mQab98nlMn5MH+5dNg/dPNUFE+Cihez6YD9x029pZLGwF2nwJHNs7Bc5qL5zaHScemWQwEqB6fzt/PBtpkIGhHJtBOZtKGBnjyhgq/D8BvAvhba0vdtqULNJzhs55gBUX2IB2AteuDZlNS/ooc5kuTi93I/xRHDu+J4D3rASh9ejeUk02PUvTSN5D3yreQt/RryLj2FYgS6x+l4TNsAA2aC0OmnAejntkFhe/8Ctn3r4PhFCXrnyTY49IUp+PRGAZUbG9yZnjIDLj5bch//SfIe/lfkPfEDhiFdD/7ptch6473IefJXZDzwpdQ9u6vUPjEdpCuXAyVL30FFe//AcVv/ggFLyII4Gey7l2NDOJO6J/bBH2RCfSNSWKmAQmhoU15bJLYNJk9KCI/TmMIy16L1Uu44TF9npKS1Hl6NiWBg9lpitfXrjikbBqvur8XAGs+kd67uDgX1j0+mjm8ujaOhyNEd1k7qslM+Ts3kdK3MsWnyTSdm2cyxe/YMhe6tqFsXwDbXp6LJoDETIDowRLLkYgbNREKH9sEdZs7Iev2t8BVOgNYFmJcut4EcHGoryvgA5BFCbm6RMPAUj1QhrsDgzfY+TnThSFJGdLjNyK72T4T1j/VDJWV+UA7tTwZaNjYmy9tAthzBhzePA/PaT6CwHGKzJHPlc6Zje5qCfgHNkxkzkECzc6NjfD0jVV472UGEDlI4hYl2Q2ZfsRAwl2B2YtMFHucCWXXkW3uf86TLBaRcgxSjprH7O+1nyXfFvUswN/XL2YkboLDw/pnjf087cx7YNSDbVC0+HMoIeXHTbH6g9+hbPGnUPjcXih8/d+Qh+9l3bMavFc8B95LnoSMm9+E7Me3Q84SZMfv/gap5/4THEOyZHbH1qTvKAYATbjIU7sQRiF6VS7/DarWtLOwIIU+St/7DYreOwDVaw5DCaJcwpx/QP+spq7BTWeA7/LnoBiBofT9g1DwzgEoJBbx1G7IuPVtSDrpJvCUTgNKnRyQ3QQDcsfDgJwmfN4kP1clJyBxOY0Qly2Li71Pjxva43IaIC5r3E8DMsd+MiBj9JoB0uj3Yn31L9DjWF/dUxEJhUJvBJxeUQkC5X5TrUAYUrk+eOPDBuUIfdG2IwmnkCWJJ0uQi3IyGVOhNlaUClxcQgAwllFc2NiMi7pZXuiM6qPib5Z3fFKGjs2z8YhKvxUVZOs86PpwPnTtOAEBYD4CQMYSITxxWIwCAK5RE6Do8c1Qtw0g+87l4C6byQCAUkcDiT36Jqt+yurymZOXFCUJ1zhT9dmNyhhzf6oz1TqkCgmpGacuuw/BbesMWPHYJKiuLmAMQG4IMqzq5ssmAew9C45sOR7P6QQEgePxHOex8+zcQkwAwW7TDGbydG5skUERzSGKGrQjCHRtnIAAUANhdC/UYiCLfAR/EZMyNdjm0pwbbUzRiUJvx9CkMOewqDDn8PAwxzAX5ayQyK8NdZP0iRgW4f8MCimz+jgsYpiNvecYju+PEMIiFKHPOYaOEPp5ziZzd+SsK9G+fw0K0QQufuMnKME1X/n+b1CGSp9+waNo5p4ABA5Vb34HZagLZe/9DoXL9kPhS/+Cojd/hqIP/oAylIwbX4MBBRMhLHKow6YpKjqqAYDCIhTrJOfHkLGnQPbVS6HgkS2Q/+xeyEebJg+PuQ9tgFG3vc0Sg5xoEpBfoJdj+CBCzaQTbmDe0ZxF26HotX9D4du/QPnKQ1D2yteQfeOrLEVSvAzlimdBxMfey57G5yRPgXgpHi99CnyXPgk+RFPpkidAuvhxJhns+BhIFy0C34WPgPf8hyAdbSvvOQ9A2ln3sRuSftY9kHrm3TBywbXgbjoNBtQtANe4k8HTdDrEN58HA1svgkEzL4eBMy6HIXOuguHzrob+FIOPzxZICAjI8xsAgFGw7omxbNeHjbi7rZ/CqD61pgZF8TtR8btwR+zachx0ouJ3bp0P7VsXIAAsBNhxMgLAggAADFIAIE8DAHe/D+6KWT0GADsHAFRG0C0AKL0OWaKTI1UYlpLZ+OxtuFNvmQkrH58EVVUKALgVALhiMsAn58ERUv4PT2Ig0LkFz20LnueW45hZ0LFpDvMNdBAYbpLZQPv6ySgTEQCa4akba2UAMKQCayNC7LcxANBGeCS269PvJx9CtLfuTncJbiB5kyAuv5mFTgeQ0HP2mnwcgO8NKGhmx1g6FuJnCyajTGFHcriyx4UtaL9PBVfRVHak5+764yHlnAfRvN2LNv5vSOEPQMHL38KoR7eA9I8XIHH2lRCZWr1A6Dt0AtXIeM+5D/L/uR6KlnwOpWjrF7/2PeQv/hJyF30ImciWXeUzoF9sspwE5PYe/cVA8sLxMg8oRQX6xiQLEUllyUMnnoVK9gCkX/QYpKCiDZtyPkSkVs+n7r10k2SKlSn07U+joxOEGKnu2cT510L2Hcsh/5ndaDN9BaVv/gCly3+FMkRSYhFlqiw/gK8fkN+jFGNkDWX02Tf+jRd1P8q3UPrqt1C2DI8IIsUv72PZVwVLPsOL/SnLvc57djfkPbULRj31EcoOyH/iQ8h7aD3k3LcCch5YDfmPbIQCfL1wMd7YpZ+jfAFlb+yHyre+h6GTzwM7U/xMmWa6FQZg8/YqLsmDdU82MnsfNhLFnSqnmjK6T3Y+UmGi+6gMgIrfuQ13ym0noMKciABwIsBHp8K2VxYiAGS+wEwAVg6MJgABwBNboH47AsC974OncjYwBR6gMQFchsGZ2ow5JQ9CNQH05oIxa1DvOadKTi0APH9HA/7+6bDysfEyAPQ3AMCnF8KRbScjAJyC54YggOfVsXUhAwICgU4GArOZ36Njs2wStCNLam+bhEA5BZ66qY4NZ2UAoHZs0rZfU5RfBieJCQMB3IBkU8An9M8eD77zF0H+fWuYaZp167so78hyyzuQiccMfC3jFlkyb9PI7aosR3NrOa7J91hyTtad70HOXWjO3vUB5KJk37UCSsipjesw77X9cgYsrqlM3MyGt14IjuEFQi/niAjSC+ewPDa2rB/a+4MbT4X08x+G7OtfgazrXkYz4AkYgQwiKr36LAobhmtyFo6NakC3aBZW9oigQMd4yd8DINCAwqs4TtLk+mhyqJDnHy/akAlnQc5t76DifgX5VCzx8r+g4JVvoZByp5chZXr1Ozyi0Gsvfw2FL34JhYio+Ys/gfzn90IBKjg5HPOe3gm5T6Bt9dhWyHl0M+Q8vBGyEX2zHlgLWfevgqx7V0EmLZAH1kH2wxsgB5U+5+E2yMHPZNNnH98GOU8jQDy3B/JQCl/6EoFgHwyacDYyABkAZMkQogdlMgAoYQAwHpW/hU2o7dxE+eVo++JiJ8VnO/42kgWoGAtl5cCdsh0VpmvHKdC183QEgJMQALLkKMBgORU4jkyAJ7fA6I8Acu/7AOKr5wC7xhofgN/2NdUq+PxVbOFGu99j9KD7/B2O/d/n8sq1DvYkx9BEMfO5WxtYvvzKRxugsmKUhgEML7npCjzvTy+G9g9Ph87tZ0DHjtNQTpbZAAJdBzIdMnfYtdiigMAmKsOlUOhk9r1P3zyaMQAKgxGw8gZn+H0Z2uQwvA/9cIOJTK+7IR/ZZiVuCsW4CRS9Iq+fAlpHbC39C/JRyFc1SpH8lxR5WX49P4jIa/Fb5Tu/wbX4LSt8y0fbf1gLKv6wfNYHQ93F/Q1w4pXOSx45Hb2fW2Ji00ZxTJ2Bj+qegKLl8A/y5LNmB8gIwqnTKzU9oAviCbQI03roGfL1TxXC8fPOQdlCVFrVfHf1cZAw9++QMAdltiwj8XHi3Kvw9atgJAk+HznrCiYjmFwuy8xLGAoPa7kAhracC0OnoExGaT4Lhkw4EwYhCg9sPAUGNp0BI46/kTkfsx9BkHioDc2Mp2HY9Esg4fhrIfGkmyH5lNsg+dQ7IfVv90HKGXezii0nMhgnMRm3PLuPOtcwJ2BpHqx/egIbP0195tuVXR+24oLfJu/4ndtwN/wQqfF2VIrtJ0MnKch2VP6PToOuXWfC1mWnQJIv62nWlZbVAojIACZCCQLA2B0AefevgEF188GO1ymc5Sxk+MtOdY1W3IapQer9iZc/528FRs6seB+3PbVqWxMA9LKPjB6a6M16/rZGNkhjxaIGqKjIBRp7RvecaO6NlyPj+fRSOLz9b9D+0Vl4bmeinKqcI7GBExAciPXMQyBAJrCVogVoDmySfQKwVQaAvn4fQIYpSzNQD6AoFzHQITlCn8gEISKlsiHrmpegAjeKiuX/gYo3/w1Vy76GCtypyxG8y5Yis1QFWWbJUllKda9/DWUvfYPytfyZl+TPlirP2RE/V0bvvfA5ZCNLGDbzSojOaPic2rYxpzKuY7lOQ6kZcXsD3bDIaY3n1y8miYmNIgH4Gr9R6DE2Gcgft4/XJPTE+/y7v90jmqbmqjUFZBKwBCMEDoqN9sMLEzWiQIgcrkq+LPTaiHwmEfg8Ap9HJBQJkSNLbJGJJdFMRhbj64X4PkkBUrB8WYbnCY6ho9iCsQ/NYceo1KpZA5F1kOORohcp5z7IbMXIpBJ3VEp5WUx67TX902r/Huute6B/eu31kfQ9bmWopUK75TBgajgDgGcmIc2dAfCh7N0H3PEY3dfs+KQMpBSycpwK7bhbdn50JgLA2bD11dMUABgpEgDYGQMYzwqBxqIJUPDAKhhcO09OFcX3CDApg9Lh0VelsbCZkrLrREWieDITvM5OZCzyMYNJBHuOR3yNPVZfV9pVURFNmDNFGJLoS3niRvIBTIcVjzVCRXku0BguUkah75CWGy5vBfjsCjiy42wEgHPx3M5WQOA0+XwR8NoRBDqY6TMfAeA4vEYEAjOQLREATEMAGAP9KAzI+gFkaOoAlIYcivLLO6yPnX9v25BCJ66B1LPuZ1V2JW//hAr6JYgXLoL4mvkwePQJMAhl4OgTIZ5kzIn4+ASIrz+BHfVyoiInsaNnNOcz9QvxuJA9dhW1AOWw9ImQk9loHTuRIcr3I1A45u99we4HXeOswH1Q24K5JXOr8GMOABS/gM3f6SRd7ghkyKHXDQHVJvkQGAzKYgBCNq4c6pOPalMFNfzXj5gGy/UnSiXvfsz0oL+lo1vOU+/nrw9IZ0dmPyqtogiB6fNDp18MEqK5ePNbMHDqhRA+OEcgEGKfoQSPWFzolNdAyO7S9INzpSvlwCkOGQAmo4LMQgCYy5xfsFXd9U+Ud0Hc7Ulk5UeqvOMMBADcLT86GwHgPASA0w0AkIYMoAkKkAFUrz8CxYt3g/e8+yEqpaKO+jCERSUKfaJTUZA2R6HiRCWhJAq9cEcU/JLIeuIxiUwySDJKiiBE4TGajgHpRUd8nzLbhF4j5g4Z6U147YFm6No+C95b1IQAkMcAIFwHAFciAKDy7zwfOj46h50XA4HtpzIAYNdhmwICCIwdzDmIpsDGVh0A9OECgOrA9DIzkmUnRicKUUllaSmn38Oczjn/h7rvDo+i3v4earKbRks2hRBISN2SXnezm0LoCCIdKUoTG4h0pUm1YMfesFwVsSF2VDqE3gldvZbr9Xq7BVLOe875zszOzM4Gf+/ze98H/zjP7M5usm3O5/TPQbe8DK2zffYzEJFeOVpqaVvdIiShb4u28SNahMRfLYXEDyVp0TZufIs2cZP5aJQ2sbeKx/BvlOepQo/Jj7eJH0cVASteA2HxOaoR09Kpqw1DivGzZekowHX06/+PtgL/fweAUNntscgNE4EAYA/KQGOcX7cYevvJ5Q1VJDbbL/EkuSh5UmiCLOiqMxjIIv4HHtV6rr9ObEVvIXHcMnA8uh26zX8V2ldcx33b7M3Q/6UfN9YlA1UWN4MIyZQi47UAMIRjXKCy3oGJ0HRoCl/0jWj5WQFkpRcyDZXkNqg/iopyfCY0nZyDAHArAkDuqxQCUBsqeUSUJC390xHwbv8Fyj79ATwbL0Dm9IcgoXo0dC6/BpJ7jIK0HsMhq8dQcPW8BvJqBkFhj/5Q3KM3uHv0BG+PKqisqYDqGi9U9/RATU0p9KoplqWIj71JehaiFEOfXiXQF6VPzyKUQujXpwjKvblww5hy+HITAtvx6+GzFwZBdXUJAkCmCgCrEACazi2Bi8dmQ+OJOdCAn6nh+O3QcHQ6gt4tshcgEoP16BHVK17A/rFQT41CB0fCa6v7+oeB4owW0SX32zu5CYq6RsPQw3PMfR5KMT7P3/gDxvDfgGPBK0DeW6uwzt3C0OOjqVRqS6fWWxbymuJFnT9MFu19cTtbPaeXbCFqn4AYYrMG4ZXwM/zaA2jLLM0s2lGWvf4xAMCURFJTilKVxd+fHrhnzmlCAGLeqCIywILZV000koIT1ZgiVK+PlR+XJVR5nhKeKOfwRwzBmLNDyXBIvPFh6DxzLdjGLgdLVs/HKbHEJaZoDeEjTeHJjRr02ZgVmDoBPUWw+7VhnOyDoyLDryg+JfkA43xAV78Rlb6BLCNZyOOz0F2ehdZ/NkDdPASA2xAA8l6X2iTnR3XOltqiNScAKnrsU6jc/m8o+QBjz4+/hoqPv4KBH5+BcZtOwLTNh2Hxtn1w/85d8PTubfDans9h4/5PYOuB9+DgoXVw+sgL8M2xJ+DHEw/CP0/eDb+cWAq/HcdY/fhcqOfXn8ExOylq/VEEpON4m+QYKi6+34bjt6JMw8du5jgeTkyBTS8MRwAoA+rZ507A1p3HrFwwHBrPLUUAmAsNJ+ciCKAXgP+fQQD/V+PRG+V8wFQ5HJrA3xWVB+sPjOaw6dXV1ASWwVWA8FinoYVbrnggaHN+CY/UdVfyxnko2PA9FKMUPlULkY6a51qFJ3a0KMlmZZJPO8hj1hEaHch1GRptwokQ7W+SMqO001KoWzSLPywa+vAAoNAYPW0b9x/MA3CKIQdGRnnHG8WdjJjZMteZsV89+Ix+qAnji6r8qicgAECI1isQj7Pya+vFatJMS1JKq5zpuTlSu/IxEH/DQ9BhxAKIqroeLMnutlybjc6UgcyuWn4lrmNW4ND0ELenGGpfH85ZfjiKVo6sP1t9VHy0/MDx8AxUhplsHUn5yVWuJ4tZhwpTdyfs33A7pDry3yMAoNVgNBLKA0HuoVD0+GfQY8+v4Nv6N+hT+08Ysf8nuOHg9zDv6Fdwz/Gz8OzJE7D+1BH4+Ow+2HlhJ5z4+nP49psP4B/frYOL378A8P3jAD88BPCXe1CWoSxEmY/nEXy+nwnw3e0A387A4214X5bvpuNxurj9DcqXtwL8OAfWrxkJ9rxiCInJFuPArROHr1gwAgFgGQLLHVB/cj40sBcwmz8vgx7lAigEohKhDABUFfht71hoOjiWweCZFQOBQJdIQcPpN1SITvA1WkdQ111XSWoVc38b/F6o5ZxmSko3/oUbagpfOAQ2jPk51EPPycq8k5nqcJN+tb2Rb9Kw3OOy3IP2ZkhjnaarzHhXAF1r7GnkypIj8gCGVWNhMc4/ShnQ3xDETUH4I1GsRc1BpHCE1BSDUcswEyhQW2WMBoVpOiraaSjtBJZ61NeSO72oE08pNSqKzkpPBKVxAgDUx3UEGYYRY6UHnp6Prqe1S7EUVTEO2vWbBlE9JkFYTv9/hibmi0oG8xdqKMzkxKYCAGXlJbB73WhhJY9S6QstP8a+TUe1lv92toqNqPRNx+ewklw6Pg+aUPkb6xbDnndnCgCgHADPAoiYlzLGNs9wSLv5Xsic+Qg4Z9wPeTPugbKZ90D17FXQb+5yGDp/KYy98y6YtHAR3LzoTrh98TyYt/h2WLj4Zli2ZDKsWnI93LN4DKxePAIeXDwEHlo8GGUQPLzoKnh4cT94ZFF/eGQhHhf2FUe8/+ji/rBmyQCUgbDmrkHwxPLB8OiKIdCvrw/CiSGHqhEMAF2uXrFgJALAcrh04k4EgDvws81lAKCEYIMmFyAA4Aa4tH8CKv94AAwpLu0dBzteGgGTru0BzCPRwS6IOOk37JDOLn9cjwnQ7bplkHTtYq7IlL54CMo3fgdV23+DkleOAfXUU7jJ47YyiadFQw9uCbJiTjfkE20PmI7U8if4yWqaIZPRjS8LsAmTQ0jKWbQKSahWcwlt40dQd6HgdnDJnAL2QP6DKxkAmBWmHZX90qQO2X2/iu9zI3QZtQiSxi3H40KI6zMVOhVcDTT737YdrV7OlZtoTPrUYzQ93TEacscYp78PX47dVUsfK1x+cpUp3rOoIYBLM7ftFJUIZaBDllBN8wwfae4gsVCKKB0BYcXDEQCuAmtaRV/2LhSON4W+TP6/IgQQALBr3RhO9sGxG/lihyPC8gMrv2L156CQi4xWsu4OuHRyATSdXgSNp+6CXW/frgKAGAZSgDKLwwFShKiUEimyW4EU1bVIap9cLHVIKQnt2L2kY3RaWYktvaxPbHrZwPj0stEkcWkl1fGpRWUJaYXVCWkFFQmpefmdU7MLE1NcOUKyc+nYOcWZ1qW7yyfui3NdumdXEHtOUlruiKT0vPEsaXmj4rrmsNK37uhk7y5UBoBVi66FxgurZAC4EwFgnvAA0Nupp3CHcwE3cxL04v4pnAiEExPhz5+MgHcfGQR3TR8APXv4IIQtuBwyEpN0ZHf+3YlGq3T9OSh56ysesHF//BN4P/k7lKw9CF1GzINQLo1m+UugWpbgZgBAN95t5HuINgcAM8YhawAAyCEAvq+27Wn2JENqb695JsY7Gmy9p0Bs36kQi0amY8FgCOWwprs84em4slmBta3AbI2Z4CBX6lR+LTgWvQ7eDd9B5ZaL4Nv8G1RsRpd1wzeQd/cHkDDgNgjrVt4hlKi/YlyqOy68Aaeu9qwCQLTMvddRECRQ1l90fGXxjy2GQZwaa+9vZuFOOWVYqJMoVym8bcpiB4tKOCnHi52Eyx3arVQKtdesCc2ovq1tstsa0qVQfT/+WXvxGSK5ExBDAPYAxrDbD8dFMwzgRQ9H0bVmNxhdfYyPG4/PR+VHC4mK34BW/9LJxQgAS1CWwf6NcyDdWbBPbKfNZgAIs4lBFqviPXXSJFVlj0ThVBS9CY7g4VW02HQT2onYlf1C/Qaim9Dpf05A85BDbbrhkmFsNpcW6TVatO2au2rxeGj68j78PAvxcy2AevqMCACU4GTPRwaA+oM3cGIUTk6Gv3x+Ldx5kxdGDPTCTWP7Qb9elUCVnrYdZCvIreZpnNzNWrQOPOTuv/8XKMZj8XsY9689DHF9b+JdAmpIF2Rq1Lh7T2H5Ua8/4yZl9e+dhv/lVGcQzP6/X0RIStenJb5Aii4fC1mzn4eitYfA/cEPUP7R38C9/kvIuedjSBw8CyK6l6ex96INRa7sVmD/ZFzna2ZB2frz3KVXtIE69b5niiO3PBLpef8H8CFyZ0x9CNpEiwYXi46xR7sTQIO0mgtdlO+UBQtC6dkL4CGdXF38r5b5ojU0XtH2wGUX0SKpF8rjnbJ175QpKJ265Ettu5ZIbTsXSiE0DKSEEbqNweQBZEtSSHo7t6cUat+gCgC6/MfpYp+B7j8pvoj1yfI3HKfYGN19Vv6FMgCg8p9aigCwAva+Nw8BoPAgzQJEUg6A37NLdB3GuIIv/VQ/o7HvX+/xqPTamtbhYKKWcgPaizWJL/aM0ANqk1S9auF4aDy/Gq3/Yvxci/BzLhCeDll//C4aD2MIgN/Nxf0YIp2aCt9+Ng5uHOOG7mmORVf19MG8G65CACAPAL2djnYxiUlWvQP+LvH5Utbs56D81ZPgRimjzs/n90Nsr8nA03nqCLk9gClIWSISZtiUpFtEo/nujAAQavAU/F5BYD4gVDNGzRTi5MEgwHYdNh+8r58GN+pB6Xt/QR35TkzOoidTgmDm3fgDpN/2FERmVN9OIc8foxGIWYGT2sf2nAK5T++Fwg/+BoUf/gT5zx2A7rc8CnEDb4fuNz4KnldOgO/Dv0LVFz9DyTP7IQ6fz+vDaMIK0b1lRHepVViy1DI8mWvYrdqnsaWnbH4YNfOkltvb5/b7OQZj4JjyUULQjYrxjUEZCzaM2W0VePRdCzavLD50s8jVwttxVddBjHs4l4b4/Udn+bkB6UfqpMx3iz0FnOHvKLcpE4LH+pVfy5ijZGtFCJBm9ZSXIQBch3E/Wv7jM7i813BMxPsNlHEnl5hcY1Z8VJCTpCSL4Leji9ByroB/HV4MS+eOAhu62FSDpyoAT9pZk8Mla0qIFJYiSZbkTpKlW5xk6ZokWZJSJUsXhxC8HYqIFdo1TQjdJklysPBzNaKcV0XzXL6dWCqFdO4lJLGChc5pn2tNSpLCktvw60kdNi+ePRIaziEA1C1mYGtET6ARPzOXONEDgsPT4de9GB6duQVOfzQOJox0Q7s4ajDKybqqxg0vLB8Iqxf051mAVu0zRR8AeT6ytxWeVnkNddxFufoej3T12Ue8kgxAFLaZkHxoWYR1m3qohySym9Q2opsUEpEs0b5Fyl21jUwWRB2qpLC0idILn4+ShW63SxXJ2k5Zais8jx7LzFidr54BRc/uhYov/g2+T/6BAHYaHCvfh7R5L0POw1ug9IMfoei9H6EUjSZxa3BSmkqL0VfwXgBGOlq8iLFNys1rwP35L5Cz/mvIe/YgxA+azsSgVkTtyO6VfeP7TYMyjNNqtv7K7Zi5qzZCXPX1EIuKS4NDXYfMgeRRC7jFt9v1y1m6T1oF3afeD6nTH4PU2c9CxpLXwXXPB9yxl/3Ap/Lghjyw8eDnKJ9CLj6mygOf8HNo6MP+wOfgWrMd0m57Erg0SPVjquOqtGGZsgeQpYKA0gcfqk6ZOXWz98pFya3ABAAhqTHkAex+43p0dWdgbDsLAYBc39lsBesx3ufEWN0CWfkXstSfWAwXjy6ApnNLYcdb0yEtK2cdlcHadc6RpPDuUkK37E4PrZwCrz52K6x96EZ4geTBqbD2Qbo9FeUGvH8Dn1OOz7OI82v5PN7n54rnryVR/2YqP0d7/4UHp6BMhucfmMTywgMTWfj2gyQTxfEhksn4/6bAU/deDwc/Qmt/ZiU0nLoLZTGHOJTn4J4A/C7q0QOA09Phyy2T4fbJ1RAenS7RFiBbkl26e2Y1fLdlFPzp/j7MKN2yXaafFNQmWHFo81TLsK6hLcOSolqFdkmnEV/inOSEny0Y4Yfdv78gRuynbGfv9UZc3xshHiWh91SW+N43aGSKkF5TuIMwnjr/VJnsv10zCR+/AY3NGGhnr3kqPMUTY+2KGJlQKLVFb61Vu3SpVUeH5Fr6JicqPRS6PFWLr3sztHP1Pdne1fdUp9Lh0G3K/VDw2jko21oPLryWbWjUyAtlQxXruIIpwYgVOK1iYMadr4J7WwMUrDsPaTc/BhaM11qGdPaFkduMFr5VRIbkmPkMVLz3DQ9olODznBj3OO/7BPIf2wHFz+zljG7pn45B8WsnofhPx5kgseTVU1BMYQUNXSBKln36b3CjF+HZ/AvKr3wsR/Fu/hm8iK7ez1A2oXz+Xz5Xhs8p2XwRCj7+FxR98SsUrrsAiUNmi1FaRG8qwQhXVwsAWfJYrbYJSWbVUQCA77vUmq0eACbwxQ4nZiMAyJafymJ1d6LIyq8CwCL49cidAN+sgC83z4axI2qgJVkjdHmpE8+GRnbVnWMBvnsM4L/PAvz0BMDfn5CPT4rb/5DP8X3l3JMaeUoctY/T8R9P6EU5/5P8/396HO8/KssjQn56GOUhvC3LT7L8A8//aw1+jnug8dQSVP4lwss5OZ89APoeGhEQ4cJc+Pv+22DBtD4Q19XBRJyt0XqOuroYzmwYiGHBCHhhJfEBmNCC03VH5eXOooU7rHO+FE7NXlzuNW+m8W8SEqXeNhFJUsf8gZA5/xXIeWwnz4DkPLINch7F46Pb+HYeSu4jWyH30a088cfy8GaWPFlyHtoM2Q99gQYI5eGt4LjnI0jD2D5l2mOQctMjkDLlAUi+fhV0HbsEuk64mzcBEWt28csnoNuoRUDdmy3bxg8Npf0HeAxL9kTl4esXv/8jFKN3kH7D/cDUeNRafKWSgrKyYBwfUzwEHCs2gHcHfsDXz0B0xfVgicuXeGSWZublhFNnRFP6UosxTCh4689QgqFC8Ya/MJU40YUX4JeU93Qt5DyxA7If2wrZa7ZAzuM7IPep3ehV7If8tUeYNajgFRrlpWm/k1BAgn/LDERrD/EcdsGzKM8f4ufnrj0K2c/j8U+nIPfNryDv7W+h6KXjEFszEdrKbEPKfkNF8f1xtFO/9jnaaWAodmg4AWUAKEcAWD+BY344gYp/bB7H+/UYC7PynxSufz3JyUUcK9efWgQ/n1kGq5eMxPfUjd3IVqgAnRLTpbvmjoRLZ+6HiyeWwy/Hl8HPx5bBL0dlOUb3l+JRCN8+ulzIsRWy0HOW81G5TfKrek75+2V4Tr59VCtL4GeUX44uRlmokTtR7hBy5A4EsTvgZ5SLx+TPqFr+uQiGswFOzgU4Ow/+unMa3HPHYEhKzx4thaZGEuiWlbpg/7rBAAeuhku7B8CLd9cwJ2BAJ2CMQ9e/oSTu9Fl6e+ACEV4lZ2f2J5r7yJizFtwf/wOKN6KyffR3KMHbJR/9E4rpiO556Sf/FPKpkLJPFPmXfBTPK/5ISNGHePz4n+D+jIzOL1C55Teo2noRqrddQrkIFVt+hiKiwSMPGd39sKRStexskasDdEy7+RE0fqehCo2Yc/5LQN4DVQ2uTACIFWOqlKwhWnBiO63Y1cSswB2949HCukRmXR7uIWWLq74O0XIzfmF/h8I3v0awOAeFaw9DHiq76+6NQLsFMuc+Dxm3PgppU1dD6tT7IO1GDAEwDOh+w2qezEuZci/GSOKYPPkeSJ6EMmEVhwxdxy6GrqMXMB8hSdLIBSw0v582/XHIeWYf5GKMRSCQ/8ROiK0aD9zHTT9EdKbcMWbCqGszYQaO1lxs0WKJJe3yc5eXIQBM5pgf6tDqH79TVXqO91XrrwDAEraaLz98PWTmFPyTLD9VIaITu0uPLB0FF08u5wRhQ91yBIoVKOhe161i4dso9XVCGk6tgsbTd+N5fAyPDSR4u+EU3V4lzp+6m6WBnyP+h/g/+LzTK9F6k6yQX2sFnl+OsgzPLeUSJbn2bOH5cyxkqecwRs74s8xHr2ceNFHyj3oAjqA3dP5O+HrrbTBlfA9oH5/JY7vk4RQX58CBN0dAPbEl1Q6A+j0DEQB6AM01iE5AR2DSMcbYrReEvVkZTIuWuRO7FEmZd7wCpaj4BXj9FbxDo8DfQSGNBrN8x1UFSs5REruIKgzvyWO/6giwMhaMf/fOd3wskseMS/Hxsg3f8bFYTvDRqHE+vk7u+i+hDAGAPAXabEX5L4u8WSuEpgHjsqUkvGYL0WjV7KyH7CVvMNsyGaiwOOeV6QEotfN2jj5b7YvfBO+2eihCFzt58mqgZR9twhI7WuIobkuSWlg7Z6fd9BAUo7UnBC168QhElY4CS0p5l4gM39VhKWWtw1LcEUSvxFN9NN2HQlRdPNWHEta1mPu+ebpPJ/KkX5cCKSwxX6LebxZ0EVnwNsX9lIghDyWXAOC9HyD7vo8gpnwkEEWU4PzL1i/B0HZzGWfSlUEg+YKLiHXwyikPegB73pzMFz7UkSLcIQOASIrVsyxipWk8JTyAI5/MgYEDe0DL0JQIAtS8wgLY+PyN8HPdMnSJFwugqEPlq1sqK+RKjeISIMiCSnyJ5W6/oitAcJrAQQj/DSn/afnvZWnkI/7/uhUMOA34+g2nlgrh10flr1uC4gcxLmNyvR8/J3k7RynWn8WJT5Kf91P34CI4+N5UGNjfA+07i+tGatstx+MpgG0vDuVV3LB/KNTvugoa9lwFL66qRABIllpGZfD3+rs2NxmrE5o+DUrQhWFcToxRxaiIhR/8A/IxBLUvfgM6D5sLcQOnQcLQWRA/hGQmxKPBEDITElDofAKGjSTxQ+bgcQ7QHszE4fOhM8s8SBwxn7kA4gbN4L9NGoVGaMxiblpKnf4EOJ86ACVbGsCO8X14qs/DU5xURu1SiKFodx5Qy5r5NJStvwAVm/4J9vkvoheUwcDFk4JXchWAElZptz6GMfgvkP/Gl5D3/EG0xIsgMt3bg4Ym2mVWzUoaOR/y0QKXfPg3XhCas+wtaN0RL4QWHTcQ51ora+cM5mKj+DeyO38pIVHiqBPq/24njkK6q0IsqhQ3kYTIwudpvNiakE1NQEn4QxXjj1+AVoDWmBFlczyGA8QDyCUbjCn9JT6XmPm36RNMFjMA0HgAfgCYx7G/CgCkzHUiPr54fCG6xEvgt5PLYOr1/SCCYt7wVKmyygubXp0G8NW9KCvht+NkYe+SFXAp/v1y2dprAICt/Cq/VScvQCONGhAQovztCtniGwBAtvoNitXn117CQp2KCgA0niS5k/sZGtHiU7KTW5wp2XdwBtQfvhXg63mwbd0kuKqPB6w8jUnVktRIj6cQPnwK3f7D17LyN9ZezctCGvcOYFbgVvi7tUQFoO/VfOORpqQZpGWXrlG6Ftpl9/vOsXAdlLzzDRS8/zcofOsbcNy1Htq5eu/kQZ5Y0c1oUQZ95CEfhQBUDADl+o94jXALb0K+Lh9Bj1E+gseB0RCFJxWiFEjhqZ4U130fggcNZO7LxyFjxpMQleb1tQyJGya1iVlMSp7Q70YMXfdDGYYhRS8dg+QxS4BCFl68e0XTgqOCtApLskb7xkL+mu1M11WMFj4HP0za3LXQddK9kD7nRSh6+RgUkIv02X+gAGN8G7rf/OXRnHrnXN0XblF+lACRZ6ZVdleXLHIvv3pfMPmKzLA8fhlPCaAuvIAhdcp97AlQnOd+/69Q+PgOoDIm8fu17RQIAuqMvQ4AHEEBYHcAAMj1fsqKn74LlXoRKgYq5tm74cl7r4MOnbN4sWb/fhXw8Ss3AXy/Gh+jGJ2ev0xYYrL+rPyBACCUXgaBZgBAfZ7iBegAYAW7/n7lDwYAiwQAkAdDcf5Jofzc33BMNPtcOjgdmqj5qW467Hh1HPSqprXsmRguunjcOCcvFzY8gcp/ZCw07rsGGvZeA020L4EWqOztx6zAahUgzt/O+z8BALqGqDOVdlK6lrwF3k//Bfno1hcgCLhWvMN8gGRwBBu0U1P9yfLzDWgTwsp9KhezZHJjGjeNaW5bqYmnkzy6zjsxUpgxuDt6AtQjU4bvo+j105B62+MQN3gGxA64BZInruJEYxEaJO/mX8GBnkmUveZJpSvxCm8Flt0sVJzY3lOh6Ln9Ik76+Cco+ey/UPbFrxj7/BdKPvpJxEXoHSSNvINdPP5yNZznwVy94Es/AqextEMdCheBMrHHu91pHTlNkM19gXcSlH38N+YRLHmqFjqVjoQ27URHo2i6MfDoRwcuBFGeE6kAgEfkAMgaUuKr/vhczoRzBQBd/ouU9DuHSvbn1fDhn26Hzum5PSkW7tnLB1+suxngu1XoHSyASyeW+BWxTpHlsqzQuP0r5dheiBIGqIp+epUMANr7q4TSnxaK3xCg+MsC3H4BAItlxafaPiX57pRr/KLfvxEBoP7QbRj7o+U/OQ32rh8LxYUuaEkzIfj7tmyXLmW6XGfefXwweghEloJuPy1I2Xs1x/+8TEUGAB0nYIxdbVyyRps0PhmmUukaoMRaZFavF12L1kMVGp1iarb54K+Q++AnQENV5HFaqIU51kjDpbR3u+TRY//6r1Cbv2FNHUu2+btZ1Yk/+W8Vgg+63qIyKiemz3gKSmlcGd8HEYi6PxPVKg9KKVr+so1/hWI0nAl9boTWEV39uxivZEowteOJhjc6ZkrtC66BgtWfMCsLt2m++w1z+Lnf+xZKntgFCX3xw3VIxS9J2+7Y/ETg797aowMGZWAnS7fuS+nSinT0/tC18l3mbKfW0nLaxjLvFWif3e97mmcQOwr1fy+ahwKXg6qNQCFpHd3lbgSASWwNuQxIbjEN+1APACrNL8cWAPz1Adj65gzILiwCanTKLiqBTa/dgpb/XvgNHxcu9mJZ6ZbKILDc756rILACgUUGg9OKQgtAUFx9Iav8sT4l+pTYv05Yfbb8dQoAKIm+u2Trv5jdfvF+FsoxP34GdPubqJ2ZZxpEhyNgzH/xIIYvX86Cug8mgrvUCSHtk/H7yZCoaSk1M/Pp955GpacFKIdHMCU4kPLvpcUpYmsw7O0Lr97r47ZelRNQG34pFloh2YjWE5laZQBoHY0gP+cFqEJDRJ2oblQ84uaP7TkBWoYn2iy8ck1b+vXPnQigd+rG002vScOMgEh667dP8f9EI9cGDV777L4Xsua/wnTgRXjNFWIoLBKN1DGL1+BrpyC+z01AC3PDNEtxruhZAIumb5+XbKAnEJlZPS+2702QPPk+SMd4hzj1YvvfClHOPru4CYcBQFnTpE2uBd9xp+2+CzORcD7a+RhuE7fVQRB1j5ugk6bbRKcVVzMBih7fDpWIxJS5daN0u24liB+RqgIZ6vtSE3+aNlPtqmplGMjt1QLALLjECbE57AlcOjYP4MISOLZpFowe1ReksO5Sqqtg24ev3Ab1X94LDWfuQqAQ1YEGVemU2H+Z7P4L0YKACga6fIAGFOhxXbJvhQZIhHfRqFh9BgClji+y/ZfkTD+19VJJs0FW/iaaaeAmp9mc8Pvl4G0A3y6Auk9vgmFXl0FIR+LFS5OoYzAlLWPeM8t7Qj2RpJLy7xvCexOa9tCqtAG8Kr2JPYDe8Nq9Xp4FaNXewVyLYYZwy9/WrJnKjBbM1G25g9QhpU68BzwY5pXTsBB6eRXv/hm6DJ8HRBLDbj+FmVqqLg2wWKPtQbcGmRslvyGz2gLXlCkGkj4TMWNTAjFz4WuQ8/AXkLtmG+Tc9xFQDq0TrQyjrlMq/SnzHLYr3AOwapY0MEsLfpG0Kox68ImbLyqr+q7IVG8RDewQaSNt6aEfShnYscbYTS15MOveFp/fkhZU4kVB0lqWNnzfjrczpZadMqTW8tCP1bDoUt0jz4SNLim2xwTIve8TcH/wI4Ypf4e85w9DlxHzoW37FJ78Uzj0VJ43SgTFitntMJt/TTRx5tHijDIGgAkyvddMuHSEugFnydNws+CnfbNg0tgeqPxdO3i9ZfDeczdA07lVaDVXoPVfyApIlYFfqdZ+ZIEsC+HnI4vg56OLZVkiy1Kd+HsDUPD2r3juV01d3/88Ud//5dhd4si3qc6/iGv8Px9dwCJe+074L9X4D8+HXw/Pg18Oz4VfDs2GXw/NQrkdfj4wA349KMhN4MIC+PCl66F/HzfQ98FMwdbuLVNSM2Y+sqAa/lNLlF9DmP2Xkn5Newax8vOadLT+tEYd9vRkAAjpmCUDQLYK8haVPEYDADFidiOM6NvQytL11eWaWVDy4lHm3PdSXf+lI5A4eCZYiLCTkmr0GyoMPvJ1TOVG4l4gaa+RdjrJ9vcl2JymXYdaYNABCJX7aMKxXSpPwpI3QHsFOpUO490EkekVQ2gLVijNAMS6dN7F/yYQ/D8BANUFs4mkIK9RoqEdrv+ncJ2TY3DOsLrUISJLAADYmwUAeo0O+EMlJrjadY53tkzAH6NznKNF53hHSzomxjsiEuOywpMTHNXxtFIqOnDltRrX0+ilvBosunw0txhzc9KmnyHv6X2QMOAWMatg7dJBqUaEyNUJaipRkoN+AMhGAMgQAPDGdTwF2ERUX0dmsBDZZ+Px22D76+PB6yuE0tI82PzaJICvlqJLvhh+w7hfWN27AM4sBfjuHoAf7sWwAMHh+7uF/OVumcjjPlnul2W1LHj7B1n4/AN4+0GUBzTP1Tz/h9Xy/7lXvBb/b3qNVUK+X4myAt/LcrTs+J6+XYK3FwN8s5AtPXyD8uf5eHsecxm+8+Q4KCktZo7AtjG5TOiRmOLMfvDOnvCPXWT5h8IlXhUuAIB2AjbRmvTdfcX69J3VCAA9MAQoRwBAkO/g4iErBWiJICOMwJcYmWNzxM68ODFnz78P9Zr0mgj5T+/l+j417RQ/tx+V/3ZOKlKvvjVWy0blV06iNZNad6uU2qRkS22628URpW1KOuV2WOh8GHm5/3MAUNea06AahcuRyZJ/S1FSCFWrKHkdpvT/a/pNrmAAcGhIGg2ru5VderL4Z7Ptev6/aO2whp78Q+tChdlo9jxDyu7s3D/HVQK32wtgemY+Sh7clpUHM1BmOvJhpj0fVuWVwQR7MXSyZQVdKMreB/EFEqkodd0VXwPZD3wGRe98DyUf/A2Knz8IMZXjIaK71xWZWtGLpbuvlLyZMLQk/o3FoistUgYArgKsG8uEF3DsFmb7rT8yHcOB2xAApsHWV8fCE8uvgf1vT2EFunhkJlw8Og+t/gJ5gu4u+O3kUvh61wI4s2U+XNg6H85tngtnN8+Gs1/MwSPe3jIPBc9vuUOW+Sxn6fbmO+A8Hs+yLIBzWxfg8U483qE+/zz+T5YtdJyHMhdvz+XXETJHltkos+D8F7fDuc9vQ5kG5z+7Fc5tuhnOopz55Ca48NmNcP7zG+HtJ8ZBaqbrKVKkyMQCqUVHpxSXktP+vjv6wj92jwU4Php+2ynvRyQA2I0ewK4BYm36blqh3guadlYB1FbDn+72oAeGIUAHpwYAxJGUmOfq24st0mppGJUqvvdk3kOZv+EHKNz4Vyh64SB0vvo2aE2gHZ+toQHTj++GdMiSYpIckjMnGzIdzgMZducXGXYHS7rd8SFJmt31lj3b9e+u6dkTaERbb1h+z5JaLRGNzJgt7yPk/ZM2p3+ZabQ+DLnC9wIYl4JkGcYp5RHSGLNFlObjrKGaTK8yb8CNNlGpUo8kB+zxVcABjxv2kpR7YD/KQW85HPZ54ZDPBz/06gFvu32QnZh9yCpTiFmMHIPq6ziEp9K+u0SdgXQBUUa29O2voWTtYXAueQMyZ78AWXNehKx5L4N9/ktAnY/qZ4wVHAQR8jRgWXmpTAgylQlBLh2+CRqO3gJNR2lJxjT4R+3N6DITIMyUacFoVmAO5weoaxBOL4Evty+AwYMqIc2Zt9mNn62gqBDyC/MhDyW/sADyi1CKC/F8EUt+sSKF/NwCPOYXKVLAx4LiIvEYSiHeJuFz9DfFBXi+gP93AYn8PDrHz6fXKcT7+PoFBXmQl5+Dkg25KIXFeUBlvZgucmkUwV5qlyXZknOkxTN7w79qJwCcvA7dfnT/9w2DJt6WNBiVfiBbfyDXH61/w44aaNheAbC7Gl5Z6UGlTZda8SyAnzfCylOZOaq0RVBoG5PNCT/aAVH43D5W/Lx3voXi109D/ICbuZ+eaekNv7tymzgHaYx56rgK+GnXjXD2/WvhzMaRcOq9EVC3AeXd4XDinWFw9M3h8N0X42HNXVdB1/TcyaIV3q5Rfu01ph9DNp4LWKKjjllnBYx4W6Ov8BAg1FiSi1b65A2sKqq194t2L70a5xnmrK3yTHUExZPt0qWSJBd84vbAIVSMIz5U+govHK2sgBNVFVDHUgl/7dUTtiJIDE3Lh3C8cFpHKzGkcV248r4QZGiDMIYqiYOmQ9Eze6Ec40c3upHUuVi07iwUvnYGCt/6GorWn4f4fjeCtaMgF2EvIJrKgA4ZAEpg1+vXMt0VHL2RN/4wAeaRmzksIO5/OHG7AICjMjvQMblacFy0D9dtmg0Z9txtUstug6OI2agTrQATSSRqoeUlKkyNnqkSpLSV27KJCy9EvZ0lU6hnck+5IEcREiL/LyGCbl08D7+LDnZO5tL/ECQsdn59ZQtz2/ZyjZtDKPE3pKxh+D1Q917HzpnSzBsq4Z+7J6Ly017A0aj4YjU4bUxqQgBQrH8TWv+GnT2hcUcPaEQAaNrdQwaA7qIT0CZKblSZIQq4jAmrIH/Fu0DLP6iZLGf525CL4VvxKyc4u15K/flvfskdfKFymy0vPzEp3SpJ6HYxqdKahb3RI7sV4OB4gEPosRCtuyqjEcBGYLgzGdau7I2/fXdONCtzBlqKsOBUYeacAYFhg13nUaiewJW8GzAg7jHW9KONgxoKKYVDRbgwQ1bdqnOvHAgAiNR4odk7u15+Or8Uaj0eOIAWfz8CwAFU+kMox6pR8Hi+uhr2IgDMchRBJCI1bfoNi9Ey/wQShAjeuQwmGKFprYoN30I5TR1u/Q3cW3+FUrq9qwm8Oy5BlyGz8CLACys6Xd4TT2usZQDwFMOu10ZB46HJAEduYOYb3v5DnPiHiQrrVvQKpsElIscgKvBjCgDM4iYaODkHTn58G6RnZW+QWiYPiOqcyxaQmWWiRX05Ik4s7KAEZbiy7CNeXjTBOxdzWcJYlHiZkpe5IoHJjVQ5GvGzDYnnUINWHv8PsVZb89y4bHUAJ7ST4HJUwZwaaTokS1NGl8LXW1CJThDl9xho3DtK7EfcOwxj/CEiAbi7P1t/jv3R+jfuqEbxoTdQDS+vcEOrqBSpBXoB4TaRb2kdjiE4fs/5y96GCpoKff8HLt96iFWHek7o9qZ/IWh/C2nTHgMrtdhGpnDeSW3c0lRylPVibfCays7Lg7cfGQiNpybiex3D0rQXFR+lcd8oaEDwurSLVp5NgLtnVYDUMm5RuEwOG8AmbDMms01K15rdjNZoJanpUNmp1Ov0j8AJaP2fAICxbKIBAGuM4bYGAOhIlkBCK9Q93jV8ZXYx7Pd64Rha/oMoR1Dpj1RVoRdQBScrK+FMBXoCCACP5JRAJFrEFmilIgwA4F/qoXgo1JFYwNtdItKqxmTcuob3tjtXfwyOVe+zZNOCSbwfWzEeBG1YhmASisnUAEAR7PrTcGg8cD0ArcE6OEUGAFqIQUSYAgQamB2YOuZmiAYa4g0g2rCTs+HkR9Mg0+6qbdG6a2W7ztliww8rfg6XuHiRB5FwWLvGtrAkulpaOue1CkuMo5bqNtaurWmNdZuwpNZtw5JakNDtNtakMEpotrUm2kIsiYl8tHaJbGvt0k4R5fE21sR4IZ2T21gTslpbExxtwrqE0f8gAg0CvDAlYcWDYeR1pEstrV2jBvbJh0NvobKcmQC/1dLOP63yYwiwh9alD9QAQC+2/g07KlF8nAd4eXmZDABpDAB0PbUOT2zXBl/DuXgdb9/No7bet/8M+W+LYzECAmX8s1duACpDK7Ru/klOjfLJVjUUPZuWkenSiMHoSa5H7+TIOHy/Y1ka942Dpn20qwDDuT2joX73cLiI92+fVA6SlHBXOP7m1hj/piu/q+40AQB7AABYA67FPyAANEefbOb2WA1Zf6smLDB+AcZ6K10IrdAljYtzSrfai+AAKnodWnwFAI6inMBzJ1H5T5T74GsEgLcL3BCNrr2Elj3S5mx+gkzu6LLKFs+SWCx1yL0KOuaj5PS/1BFvE6lpp/yBEN61zL9lVwEAZTOQmwBgKG/AhUMToP7AJGg4RPTXAgDEdhxZmCr8Vm6bpUoBA8AJ8gCmQbrD+ZnUsst1ynZgsro0HRbROU+Kz/DcEp/lmW/L9EzomFbmap/mdkWluTOov5zKSREZlddFZlTdpAjdpxXVtCUnKr1yLAmNxfLj6dW3sGRU3x6ZXjUxIr1icGRaxYCINF91eJq3jBiUItJ9fSMyqmdE2Xu9HpVeNdmakK9vyLFlcgghtYhf/NDCPghik+CXnUNQ8VH5advP3iEsTVz+G4TKj+4/xf/o/gMBwM5qjv8btnvxfjW8gh5A68hkPwDEEh248ACy0eV3f/BXKKQx8ndpYo94Af/CHgGt1yZ2KNF2nClz/Gl4DDU5Js4N0URiSLeMpTN6wn92k8KPQhkDsH+sKk0IBrDvWjw/Gr76cCiMHVoGNPQVTu3l0VoqcXuAMdQPKWkBQD/EFNh3oOk3uZJDAGszDCxmyq11vyzacxpyzmAAoNTzqdGnf/c82FddBad7VCEQ+BAAKuAoKv7xCh8CgA+OebzwHQLAtpJyyI7N2tOGJq8oxNDN+gcyxujYgzWdXKHG5I1ulZldngWwMx9AibsAdv4JL3S6kA7SKuzrMAYm7vspvCqbl4QwGMjCocEtCBC34u3p3Dx08pNbIc2VvU1q3bWnCgC0eSeiu1TdfxAsvW8pLHzsEbhlzTNw7cMvwsAHX4Oa1evBu/odKLt/IxQ/8CEUPfgxyidQ+OCnUPDgJjx+DvkoeQ9+BnkPoTz8OeSSPPKFkIe/gBx8nEVeh52trMR+9AsowOeUPF0Lefds5G5OXkzaIV2t5oTwctCk6nvm9UJLOp7XfSsuPyv+HnT7a69CpafYX1b+3fjcXT3Q6ldC03Z0/7eX4/0q+BMDAHoAkUoI4BS0WwjQrjnPQukL+yGPOCKe2AX5T+/h5J9zwSvQqWwYbxXWeZ7RJpyIcscgA4Clc9nr9+N7OjsRLu1Ez2UfTSbSgJIAAvICgJa74mf67PnB0KO6FKRIu8gB/M6uVD1BiUOf4VfC32hzg3pFVwGstiBv+H8oXN9lCVwDbdHUW8PxNrnzrgTnlm0V1XAaPYD93nI4hMp+mADA54U6LwIAegDfYIiwv6wMRqTkQHv8u9adqEtQASCnprnEEUAgqQqzD8vSSXDNUwLNbHlEOFUBLBlSqacQdr0yCBrI+h0YA/X7aA02AgHtCNyPMSZ5BAcnC6H9eIencsmw/pDIEcDx26Du41sg05VzjmrQ7RNzpNY0zdiuu+Tr0ROeeGwhfLTpeXjug9fh7o8+glkfboVJG/fAyA0H4aoNx6DXhtNQ9e558G24AN4NX0H5hj9D+XvfQvnG7zFmppZYYS1LUUo0Qgy71J5ahLeLMK4uRqHe+dIPf+R5CTet2n4f4+yPfoCyV45C56tuEUSc6F0RMzCFUGRN753fE0MfdKN3DkblJ7kaAK0+7Cbl78uilP1gVw0A1f53CABoIgDYXQWvrnRDm3apMiWYw28giBOwe3lqRFb1orCMiuFhaeW5YWneUvJawpNLBXArW3ZNDZP4X9QlGtJJeG+ZjsyD29fiezszTgDA3hECBKhdGYU9gkPoHRy7Hp5e1h+BuXB/22gXVw8Cln4Ee025S1C5zlUuSsPj+rDXrtsrcMWGAGZuTjDShmBAEaZuQnHo9qsZh4QIACQEgM5oFV4tLUer74NDqOgHUemP+HwIAD4EgAo4ife/RGA44fHAPdnF0CXeaWuBChwuKy7/ELrPYDZg5CcD0W0QMowDW+WmpogEfG/WDKnMjQDw0kBoJOt3YCQnwJp4RThZFfIIruf8QOMBWok1UQaBKSJZeEhQidd9NBUBIPsssQJHdUEAoIUY3XPj1zwwGw5sfxI2bnwUHnzhIZj5+ONw3ZoXYNhjr8NVj70FvR57D3xrPoKyRz+FkjWboGjNF1C4ZgtL/mPbULYz/Vr+4zsgj5iWUHJkyebjLsh5YidL3pO7IR+tbP7TdNwJxS8egbJ3EUw+/zdUfvFvKH/lCCQOmgY0NBXGXPwunmi8bx4q9JFrEQAGiWQfxvuguPy1ZPV7YwhANf8aFHwu1f53VmgAoBJevdsNVJFpyaSgisUU/fVE3NnKkpjeyprYtZUloah1aEIpHdtQbqKTvFjjMsaIrDctHqXuv3FDS+Hsu/gej43AOH+YCFkIvAkEUBr3jmYAgLM3wKwpVUDeGCdclS0+uuvI6V99F+Ns5j0YWY4cAXyGqg78IdaDm01ladpwQ1UAMOdPtxi+HOPSRMUy05feApG7E55bhIq9CxX8OAOAF46inEA5hcp/2lcO5xAAzqNXsMlTAdkJzn1S+wwpMlazckn7w8mJJotuiaOeWjvUpuWI139mBgBKAqoAcJUYdDlASa9hslWh9dfXIgCM5cWhTegV0NrwxkPXCyBgMJjEpcMTH06GdKdrOy8God2A+P8dRT748M374M8nXoUH7p8Lvl79IK9mIGT1uAYyakZBWq+xkNJrHHTtOR669LwOEnteD517ToSEXih4VEgsidwyvpeQOIMwAWbvySwJfW5AUe6Lx7LmPA/et78C3wffQ799AA50x8O7uVtYbfJqsDZd+tw3rxIBYCTP9pPLz8k+Jd5H5Yfd6CFQy++Oanb9G1H5YScq/w6NB3CPB2itlwoAmrhZrNWWV2rFaRZ2xuX4p+dimicRofkCKTJTojj+qaV94b87RiBIDxO9CvxbUdKSwBuFZhcOjoFLx6bAsEEU/6ekR3XO8Sv8/xUAOH4nAPxBVoMZO6sswab3ZOXSrjzSbWtRlyka2ic1BA/U7x+JxyGpefBpiRvOEACUe+EYHk+Wl6Pye+EsAsBZBIA/V1XCuR41MKhrNlC5JzwuO+gaZjPQsWjmHEJtdkN2Vt/VSBcqtwJ7CmDXy/3x4rkGLf4QeeJNgEAjyf5RvDq8iV1MjC0PonXhEGE8NB3CMOHIFASACZDucHwmtelWQnsBaLW5vcAHb7y8Cv5y7h2YNXsqSFLMSy15NXh3jI+pIy4dJZVJVLhlWRGVujqZe+VDosSxjSwhmnMhkXQ7hYX+htpVWxN1drsUCZF3HSVASx7eBNUf/wA1W/8LWTOeAFrLbe1k53CJAWA+AcBwqN+F7n6tovhKvF/DMT+5/U3k9lPZD8UPAF5uBCIAaNNBwwloC8wvKRn00Mt24PknQZXfnQEgPF3q2DlD2v8mKvjJ66G+djiX+4AUXv6t6vcSMIxk8D7/wWioqCiBFiFpEVyZMfEygoGP1WxdWECbsBkwOK/s7cDWIC6/9XJfhMkGYUuM3fz/2vTxktLVl5XgePztYjd8VVkBhzzl6PaT9UfFxzDgPMpZBIKvK33wVXUFrMougfSEnPmtUVHDNQs9zL0QTR+2uk5K8/6MpUoZOEQnYGbL0rJ82PliX852w/6refCFml+4AYaAgKwLXVQIBLAfXUwEgkaajaesM60UPzYRTn44HgEgCwGgazmvB++UgQDggddfXglfnXobZs67BaSwbmG8MSjGpd81b+r+6r9fLW+CLu6MDvwOCPh4kAWtcbuM6jn26WugCgGgx/bfIG3aGiDKNkunDE5UEgCsno8W/chQjKf7yDF/b1b+pt3o8qNyU5IPZMvftAMVnmSnl5XfHwKUQZv2aSorsEUzLWrV0X7pLW+A62yIp/2zGw6JGKCKS3Lhh83juL5/qXak+D3YUxsFDQgEl6j55yB6AbUjYN0D/cGRWwBSRBZvgdK58dHBrwttDB/MyFhsfk9AvTY1/AR/iO3AAUqvI9O0SyGxihUVtVOrcTe6sipc8wUYPQLFC2hNk3xoIZ7Md8OFqio4hpb/lGz5z+PxQoVPFi+GAeghVFXD0O7447VLxzBA720EfOFmO95VjsDglkb0AWS0Li3LRQBAN7cWXd+9AzCupHBgkCC9oDZYBQgYDIYLi0Newf5rGQzgyHVw8v2xkO5y7CF3kzwASj5m4Gd98YXlUHf0Tbh1JgFAchtBFZVtIC81lpScAXvrrZqts8bPqWU9FpRvDnlwKoPp39NvfBA8738Pvm2/QvdbHoGIriXcDMXrwUO6uhgADg+Ghp29WPkb0eVvokw/Kn7jLuHuwy4fK70qu6j+jwCww4N/U8EA0JpzAHYxDqzlaDSUk7XNZf5qjn49t9aIUNzfsn2WFJucLd1xSzX8dxd+5yfHo7UXgCxi/5HcuUi1f/Jmft05DG4d74GOiU4EDpE7sMqdgAGeiUEH/O9B8YCV792pVpP8jzt1YgnQhSvRAwimFDZhPZSkWkisP45WGiZCbSYukiGGMjLyUgaXMvqt8IKc6yiCAxzzeznuJ+U/Lyu9UP5yBoUfa6rgDnshNwWFK0qiVewgIYnfkjjV3IQ1CGMRewCWTKm0LA92ru3BLa5EbtHA7a79xcw7gQA1wqBX0ETlMdUrGAZN+2R389BYqHt/DAKAcw/VmxkAogUAPPfccjh8cD1MnYYhgCUplYatwmyu39GLcTmmJb2lMi69ZA+AKLVTfb7UqQ9AyYZveTdD95sfhkgGALsfAOahkh9Cz2cHuvpo9amzj5p7mtDiN+70qQoPGuvPALCj3A8Aq0qFB4CKSkxLYaohcJp7kjoWYGOI59Tt9YtKEJyE6a6cfV+8OFR4XofQC+Py32jhmXH/AgLALvxtTlzLIOEpy4ZWEWmc/bfY7Obr2WxBPABDr4BFx6dhmEzUcW78AQDAlMrLZgIAGqIEtWPqdwOAXdcg0SZGLKzsn5wDG0vK4FsMA854FQAoZwA4pwGAb/H4ckEJlCbhjyjvF7Qq4Ycm4WcOAHrLEgwAImUAKEEA2LG2mjPdRG5Rz1nvvjzzDrUIAkyAMYjr4gQGAgiEZ0BAAAdHQ93G0ZDhcO7QA0A5PP3sCti7dx1MumUKSCFdyiy23wkAxt9IA75ma60D/ocCACnl3bpPug+K3/4aPJ/9WwBAcqkfANp2LVo9DxX60ECo31HF7n7TLoz1d5G7X8FxPiv8Dq8eAEj50f1v2oYAgM/9kwYAwtXxXc06eZv5b6G3+uZbgHmHIwJAZUUe/H0nKv/hMdzkI5RfBgCUJvQIGvcMh4aD18L+N0ZC11T7MMmaJvG69pjgAGDRlvBs2mS4f/ZApRhrDgBi/gAAYGpJNB9cN/mnVTgloWaMiQxxrDYRp/3C28qTg4m2rLDHckvgpx5VDADnyAtQAMAnRCQEPXDY64XbsjAMwNAhRH1tLZtLkGSS9v02Y0n9AJCLAOATya7aGriEQNBYi2BQ25uTYY0IBI17ZI9gz1UAMhg0UM2cEocHhkPdhuEIAA4/AGDIk5HnhSeeXgk7d62D62+UAUDNkdh179/0N/kdABA0g24TTDuRKZ647tffDcXrzkL5J/+AVASAiOQyDQB0y1k9z40g1g8ubfdxeY8UGnaRkitWv1yI4v7v0AKAWwaAMnUxSHisidVvDgA0laSA/A7vBHRIHRPt0h034ns4QiW+UZztVy0/gcCBUVC/B28fHwc/fTEC5k6tgA6dHXJOwm8UQk36/C1BtgWr5WUt76CJ0hu96yucEUi/REONpU3yAqEm01jGUonO8pr+wP6yHH8YvEim24vgqx7VqOgeGQC8MgAIQCAAOFnugR97VMLaglKIj05X30tYgOfRfPlI9z41oKULAUpzYOfzXnR3KzmjXb+D4l/KfvcUM++7BRCQV9BYS54BggFKA4YJTeghwL5r4OS7Q0QSEAEgij2ALCkdAWDNk6tgy/Z1MP4GAoDECo5BbU4DLdXly2AWbQlLd95pQsIqpvFoZJoAIGX8Cih55QSUf/gjpN5EAOAOtWgBYE4ZKlBvaNhWLuJ9rdLT7e2a25rHGAC2e0QSkBqBeDGIPWAzkKkECRGM1ZpwrtSktq2uzOdSLYVgsJ+4CUeopVqQvYGLtXj//CQ48MZw6J6Z/ihNVlq4f0STIDUxetqcgF/hg6wot5mIMTEY80cBgGY+iGk21OSC02ZSg3ECas9JHTOlXim58F6JGy6glT/PFt8jrD7drhDlwDq0/t9W+mBbmRvGpuWBkkeIsOkHjtThjmbnHOym1lUAQBYDwI7n8GKmi78W415yfbnhpQcCQA2CQU/uf+cpOAoTaskr6MPdcVwu23sVnHxnEGTYM7dwEpCrAFlSWq4XHn5sJWza/BqMmTwRaDuvRRtKaUMymz1oaUoPYs7LtLJqASBdImvfbcwSJtrwbPgGUqbeD+HdylSFoE5ABoB9vaBhq0d28QOVXRcCKB4Auv8cAhAAaDwAsRtQlI/DdL9VM23pBmuquNvhzNzctWjmJDdcOjYOw7OhrPxNe2UA2CtKfmImYCRc2j8Gnl3RH1q1SxVzGHEOuUfEHlBtsJhl+bXesM1PR9esJ2MLPH/lAoBBWXTxmYaIU0+Q6OcGCFVLO05/f360WTnOHADaosTFZkl32vPh26oKBoAz3nIZAMrVfoCzXjrv4crAq0UesGFM3aoj/qCa7LD6mkqmNsY8htTmI7RgwFUA2QPYTgBAF/Zun5hwQxAABoIqufONuuDQI9hdw40x5BUQJTaDw96+UPdOf8jIyvyUKKh4FoABoLzxgTUr4MNNr8DIiROAiDYtcnOU1eyiszmarVo017oaALy03q0jAgAqe9eRC6Dw6VooW38WkifdjQBQqlo7TgLOKZUBwK1ReFm2l2s8AA0QbNfmAIQH0DoqVd0LoMv6B7SKO0w/v/F+CM8rOCVXrgveeRC/57oxCAAjOM4naSKhuj+CQMPukdCE4cGJN6+BkUPKoXWHLOY8CIs1Cw8N7yHAGNqD5C3shhxUMyX1K3cWoHkA0IKARccApFV4pywGAFA68mzBAYBbg9ulS1cl5/Ao8DlU8nNe2fprAIDOnSp3ww9VXtjnLoeaRCd7ASEB8wCivTcsWvsDaFw3m/ZCNNKCCwAoYQBwyxltL7rCPrne7WMQEFLFXoHiGRAYUNnMDwD9AgEgx/Pv+x5eBhs+egmGXycAgLsaYwMBwGh9zIDADOTMeO6UmFUFgOHzua245LU66DZhJdDKNnMAKPMrvQ4APEEBoFELAO1Sgy8GaSZOthhKa6Hyber9l0KTE+bd1AP+smUk1NfK1l8GABbaT8iz/8MBzk2A11b3g/ikjFZhSh5CXkZq1Sq3Wq4L5trbDe/ZaQoA1j8kAMQErwBYgmRhrZp6c7AmCkuA+2aeoCMAaNkhU8rs7Hrg6YIyVvivK7xyN6AAgXNyW/DZcnwMAeKE2wMP5pZB5zhnCwohIgx8BWYAoLqdNkegJbJpk4BZAgCeLUOlRwu4my5qusBlANipgIByrBSDMAgEjQgEnDjc0wfq3u4HmfZMLgNGySFAarbnm1Wrl8Kb770AQ8Zex2VAfk+xzgALFDCoZTa0ZXIuLAAAlN/LxWxAZO2Ths3hycGiV45D1+tXAu3c0wHAbAoBesoA4DF4AR7NOUMIoAJAhQgB2qcxy1BkbOBqMOOOyqC7K9UtzoLAxNoxWXrnkYEAZyfBxR1DUfnR7TcBAZoJuHRsAiyaVg1S66R+AmTNe0Z057TNbWp+SOsBODVhrz14C/AfZRrQYkS8Zth8jV1T6qimKYuqPTCZYuBdC1U7A51MytG/qxMOVVTAN0QLhgp/RlF+SgxiCEByDkHgKwSGg75KKO/iApoPCDfZ+HM5tlfjD8echewBZEmlJdmw/ZkykdDaSRe1YvkICHzyUQi3wtI5JUygrHltDXoAvREAMvaSB0CeBTUCdc/2nFtx7xJ4df0zMGj0WCAykKBWOyYwIWU15WOwG8SstVskGgUAlEiJ18yE7Ps/gcK1h6DrhBUQllwm71AQAHDfbPQA9iIAbCkT1l6x+rI0bdMmBBUp51FgbRlQnwMwWFfVmNgDSn5aw8QhJrrtrch9x+eNHuyB0+8OBTg+Fi7tFu4+eQEiBMD7tcNFX8b+EVD78kAY0LsEpIhMTvwFTfZpwDZUV1K2+5mzbYGTrn5mLP8ovFklxxpzpa8GswWj8bIbGIHs+qaaZielnIYkm76WHWrzNxVxGIDxPE0Iri0sY+t/HhVdKQtSKZD7AxAAKBfwNd7+yueDlc5iSE1wTWiljgmbtSrbA8ObIAxISg6guMQFW54uEyHALnFhC/dXc8FrrZ/sHag18tpq9AB6QoY9Y6vUJjWd6s5EYJHi8hxcsmIBPP/yo9B/6GgEgG4dlCYdo6U3klTo+PQ13owumWUzJNBi9KvgGQC6FktdBs2A3Hs+hKJn9/JOu/BUb36ophPwvtkl6AHUoAdQKiu9V+fqm7n/7AHs8DJoUsPQKytL1dVg4bHOIN2lJlUjm76ZiXdT0L6GyDSpXVyqtOm5odBw5Drm9+PS396RcvJvBE8BNu2RJwFPjIe7bvVBVHxm0AGjwESkPp43S8hazfozbEF6NUymYq9wSrAgtF+GLr4wUyIOY3bUGdCQYwmy6UcZECIvYHC3bNiFLv5fMdY/Ve5RewEYABAMLpDI3sAx9AJGpeajF5AuRQWJfQPjZHvQurloBc5s6XbnQu1aN1xCF7hppwcalez3dq14/F6BrAg8CLND9MLXvdUDMrLS5TKgYLVJdnq2LlhyBzzx9IPQ++rhYhaA9xtoSqraz6HbXuwMsPyWYEm1GEMzi2zBiGyU1rN3uWoa5K3YAEVP7IDkyfdCRGb1XOICpOYqKbRbNz0AaJW93O/+bw9MCBIA1H9Rxp2Abz/gYWIPSd0NaKjW2PTJ2mCbpKjs1yoiQ+oQb5fm3FAF/9l+LcCxcdCwe4Q89DNSZiwSQknA+toR8M1no6BvTREz/9CYtyk1VzNDb8b3YTHQ3gUMyOkSy47LhDxXOgDY7CYUSXoACOBKMymPBHYb+hFWCwDK39J+9Wi8EF9CL+D7Kh+cLvdwHoAA4ALKlzIAcCiA8mO16AvIiXccJ44Bi4GUNNCzsZsitXKeLrYWEXYpy+X6Zt09qASHiOPeA/Vb3KIUtj2IaAGAGXF8UPdmNXoAaTu0ANDN4dk478658PAj90CPAUPQNU3xU0fJyShdOCAnV43klMEAwBLg+fiTnSoAdCuVEgfeCtlL10P+w19At0n3QKS9xwO09EUBAF0OYHuQ+N8EAC5RyHDQBw27KmH17GIgj6NVB4d5H4AtsFpjxsQTht5T64h0qXd1Ifx501gxc0Gu/r6RfgDYJ5S/oXaYaAzC5zw0vwckpboGtKGR4bggXsZlAUCf8LaacP0Zc0y68PKPUQY0qTPbHKbxpplHYDVxvYOOTpr1F8hH6hVvg0pC1F/j0/Jhe5kHvqukZKCHLf+XspzXCHUHnq7wwXJXEUTRcpBoe8C+P2OsrC17+kHLby3bRpPVyZSGDshGK47x/AFqBkIvYJvbkAn3x76KhRQA4BEA8BYCgCO9lrbRUCMQhQBJWWUPzpozE1avXgZVfa4Gogfzfzcm1RgD84zVzG02+e3M+zicnIcgD4C49l3L1kPO/Z9C0vjlEJ5VNZtiX2r1JgC4X+0DcOs9HgUAtgfG/0AJUwTLf6H7v/6+EvC4qUrj5LJdeKw/6aYl4LBcpqZOJTsJld+enfPfV+/rDXCYRrBHcrwPCgCwCPefyUCOXQs/bhmNr58DrdplCObloAYhyHVpArLWy81gaIycaYh9pQOAxUTRdQmO6MBxW2tzjMI2k7bVy9S0lURhNFqjB3JL4G89KtELcMsA4IEvK+Q2YQKFinIeHvoWQWKn2w0TM/IhnNY1dfJzvVnVco9/elGfZXfq4kNOdMbapdYdycvJkvpW2+H4GxXQhJ5AwzYlI+7V5wLY7feoWXDY7ua22VNvV0OWM+MCcQxGJji5E7BLRvG06bdPg+XLF4K3ZgC0QAAw7d2PNq+uWEy6Mi97MWtGUjnxGpctxZSPAteCFyF79YeQeO0iCEvzVSmzHn4A6C0agdRwxy2UHIXjfG1ikMulHri0owpWz8qDbqlpk6jmbo1xGCbjArPiwernoTFi4UcLa9eOMye6ecCqkct+NPMvx/p7lDBgOD42nMd+f9k1Ap5f2RdsXQk8Mrnv32poobYoTEAB24OdJroQvJPU1HuwNdMVe6UCgDo9FoDIdh3lVoBltwXG2RazRooYR5AWT81zFHplckPbZ0hj0gtgL9f/3UwNdsFHTUDlQrhlGMODCg+cwce/q/TBp2XlkBef9SNvmI3Vl5eU0o0lJnCG2zhGq1QoyHUlEPCWpnNTEBzrCb9tLtEoO3oFpBTb3ap7zFUDLh1WwKl3ekCmK/08rRunhZS0wrpLeuF106bfDLPnzIA8dw3GyOmaLLE9cLDKLKcRkCx06j6HaF0NnEdX5wE6pEthXQqlLldPh+y730EP4C4IS3a3FWvXRScgA8B+9ADI69npNbj/KHheeERujvkba/E5+6ph+bQc6JqaOZwy9rQIRfu7a6f8/KGO0zQzT94gsRNRCbGmKh+2PttPMBShhW/cM5RFsDQNF9Yf5dedCAqnx8H594dCpTcH6Dtt21F4EWbtuqpHGG0P7IIN1h6sfd/NdNFqcwKmI/NXpAdgUh4xZQm2XU7spo0dVlszfdMG3ncKBVLjndfdn10EP1T72PU/x1ZfFhkASE4hAHxN7cIVXngIvYYEWxa3F7eL1c7LGxXCPFlodKPbdKThkXSpV4UDvngOL/yjVZwYa5K9AR582S57BTtkq8jW0McAkOHMOKAFgKSMohkzZ90G4yZMgLjUQldotL3ZQZ7myoLN/p5aQNABtJNJNGkoiEp/6TfdD0mj7oTwFE8M8wFEy9OAnATsKUIAddhHif2FN0Dg99vn1DDkQcX0wbN3FUJyesZsoumiioM6b28gyLCaEGQYOfcV7oDW7ZKlxxfXwC8HRsFvOwdjjI/KX0sgMMzPx8CJv5FwcedQaMAQ4Z1Hr8LQIw1/uyxuGzb2GWiV1GJrPilsMSW/cepYfgKAxSb4F8zOX9mzADa7aTigjYVCVa/A/r8AAHZTtKXXoLpxK1TigSk5cIhIQXyy0muUXznS3MBpL4UJbiYUHZeWAxGobEooYDVtK7WbNi0FJHZiRZcegUBPXyZsexYV4wC1B5fJNXJjElBWkN1eqHunCgEg/SCFAJQEJLadLpnFs2bOvh16DRgCraPS+EL/XwEAw/1QW/BmLm4I6pTJS1o7FlwN0WXDEQDcEVQFEACQ5L5vVjG61zVyK7Cx5Cnc/ovkDaHy/4yg8MLSAshyZX7TumOWmrm3aFrN/QBg15zzl97UwRza84dK26p9ltQyKlUaP7QYLrw/GL2vkbyUtGGPHwAEKYvgYrhIG3/OjIHT714D1wwogTYdMzmXFNYMAARvtXYGbVdWx+PVa9weFABCY/W/wx9gHNiu6fnXWnt/4izU5gcAq+33eAPNfdl2cwISZnxBpcOLgVaGL3YVouKXwzeV6O7Lii/yAOgVVJL4z5/zlsHHZW7ol5wD1F2objQ2cf8sQfMWdt28Q5j8WVvgBekuSYU9L6JS7PWKxKDcKKRYSRUAdvng5FuVkG5P28TjwPEiB9Ils3ThmOsnQU5pT5CsKSHhNmfw8WTbZboBbfYAr8WqGVqxmGS71VZsmSW5DYZa1oQ8KSwxX96PJ/cBzCqVAaBMUwIUU4Eq6UetB/67qxyev6sAUrOyXmjdSSZ9NVz4xtySrrU2Rr+env+W3gMCbn6BE068jYp9GK37jsGs/A17hskyVBVibm7cNwz+deBaWHp7NdDEI7ceG9t3bfq+f4tJCVvNAxiB2WYOABabXTcgZPS8/hgAYIZi2ll7w+OhMroZwYHdntjgim8Ndj9G86VqSnRh3ByUKTni7W98Xu6FP1dROdDNcT8BAsn5KiFnK8vF1CCCAA0UPZdfAgVdXNDWLDNu8AQsBjDT9TForG1b3gCbIRXmZ0DtSz5ODDbuQAXZ5dEQYsg5gF1eOLm+AtKy0t5UAIDAqEtG6Zy8st6QkFY6jDbfCCIQp56Z1lihUBNo9oCLWdfebAs+hh3AXWdzBsy9h8mrrdVxYOMw0E4hTXSsLYfG/dXw2IIC6J6V+QStOtNONIbatB11gTwGwRLBvJchPF3KcOUce+/xgaLT7+BwuMTJv2EaABjOQrMATZQHOHItPLGoEoHI/jyN/IbFBtt3YQ/YV2mWtbealKh1zWusB3ZTRTe/7q9kRqCgsYzdFNV+j5W3Xua+2Xixrm2YxkaJ941Kcnh/THoeLw/5oYcP6hQPoELxAPyegAIM39RUwaMFZZwPUBo1xAy40RUNfH9m34diNdvIVq6kxA6fP4dKf7IGLnKzkIj9Gzg77hYewJtV6AFkfMxlwHjxPzt1zZdoSYjwTJyajLS5a68rizU7LWc3TLUp/9u/RMUaZFuThVfBZ8n8ePI48Fz8DPt7iySgAgBo7esJEPahJ3CwFzwwLx/S7Pa3WnW8fJ7HjHzGSLtFtGHUNRif7IxaObMK6onU4/AIEe/vGyGz/A6XlX8Y1FMicP8QqN89BPa+fg34vPnoVaXy/wl2bWmvaS211+W2ZAXkvi5j7PTivMJJQZtLZtj0HGihpvPovy8x5f8B7AYvIwhFuexetcGLs2NMprQ0uwiOo3J/WSHifkXZz8oAcJ4AoNILp/D4LQFFdRUsyymFDpT0QgWIpHbbaOMwkF1PI6ZVJENy0Cr3pNPcApUJy91OeO8xVIgjNRgKlHJWvFEXAlAfQOYuqW1aQrsEQUGluLihcmNOc/F+MGUK1X1fTpNBFKfegzOyMhsbVDSW0dJJJgTRAYDwbi5tpspABfywqRLmTcmDbulZN7XqYOchHZHwcxo8F/Owykjcqlhr8iJsSXZpya34GtuIVxEVfp/S2iu3+TIAjGAQuER7CzE8+M+OUXDt4CIIpT6QjnaVgtyMmCOgJz/GhDBWR7rqbJ4jwIyQ1aahw9NyG17JABD6OwBAvzhBMwug+bL07qg9sJfaZhjWMeEb0A/s2KU2KK2jM6X0uKzZj+cXsXJT0k8BAKH8JBgiYJhAIUEdgsR3PSrgeHUlTM4sBOK8l/DiiIr1/0Da4SRt7kMLUKFqskpDSx3r4N0EUlSmVFiQCetXF+MFqnQMetROQPIAlFmAdnInICUCrcpGo2aSexaTCo02qWSVG6fM5jj0AODUtKoaqz32AAAI7SSSgGIcWJkG9MLFzQR0VfCXT6tg1sRciIhNwzjdzgnS8FiFdNRpyiWhAwCbPbDyRDMKCMxRcRnS/Knl8O0X1MwzCi7tGsIJP3bx94iMf9M+6gEYARd34/HAcPhtz0h446EBEJOUyaFDZKLL8N1pXtcAADqyjhgRoonQVulZMQEFg74EPm4GAPYrfBjod7r2+hFNfylE5T2PcZok04zz1PaAaTxjHGW1GWItm9wR1i5V6p3sgk0eD3xDiq4oPiu9kHNyTuACPy7O7a6sgoHJOUD779rKllesCDMDAAOzrrzVlpqDtGEDKV9UZwSBsDQpOS3lzk+e9OHFKncMUnVgpxdOrPNBembqBql1Skm7+MBlkroGIBP30mjFlLyLkcvBasY+E+PUc9YZ4vFQm7HdW160yVWALpX3zkZQ21sD9ZtLRV5jrw/+uasnLJ9ejJY2VQqLc3GmX1tlscRe7joyEGfQ9xjnYNpwqkCMH5oPX390NcCJkfDfrQPx+xwi1/zFZiaR7BuOMgJ+2z0UoO5aOPkOuf55QDMcIbKHZv6agW26FkPfhUXNbTnlGN+h9pMEv1aN1QWn+ee+0gFAv8DAeflYzgT1Ar8Ip3kzkJrQsjcLONppQSUGD8cLZVJGPpztUQlfoYJfqFQUX7H+KNU+uIByvsrHj5/Fc5u9PhiakosgkK4vvQUj3wjWvRWjt8BUUqPmmUx7+r7Pn8T4f3cFNG0t5kTgiXXlAgDadLdTCCAA0tV8vkG5CGOa+R61vHk287br5vY6+heMGCw2W2I7Lwa5h8qAe3ugR1MCTTvKoGFXFayYng9x3bJa0GcO5MAPzo+n7bTT7qEk8KLXs3RKlyo9djj1dj8MMQbDb1sHQP2uQdCwm+r+1wggqBXJPyURCPuHwX+2j4L75/firD+x/YTFOYO4/ZrKj4Hfv7mkndm10FyMb7E59eFuTKCOXeFJQO0SA2dA8sKi7arTfkFm24WC1PiDXbABq71i9OUsi9wdRjsFuya4spflFMGX1RXwLSr6GeoMVMCAjqjwAgC83DfAVQOvB7aWemBcWi60pHXYNplFyMTdDja/EKYuQNVvOg7piPFrh0wpI6P7R29TOLDfC5e2FMPx171iGhBDgPbx2az8lhjzHQVWszhUSTQ1s3suzKhg0caBIfNcTViMQx/Cya8fKnMCEh9A426iAy+Bhp0+mDfRBXFdMqTWHUVfhFlpy6KlwNbtxQvs9qOELCf9IlNR+bPg5BtiA1Hjjr5waVt/aNgxQCwm3TUY34cCAkJ+3X4NLwF55d5+YEvKkEI6yQ1kpgzXml5+W2C4aolprllHM6ykYSYKNblOjcla05mDKx0AdGuSgvZp2zWc//5hoADmkxh7YPY3SHXAakTTIHvaFBeaQMDR2fXWG2Xl8CUq+VeVogtQgIA/LKDcwNlKGhYS7cLf+DywpdQN4xEE2nRIlVqiN6EsGrUELHHQL6Iw8iDolCvazmw/UliK5HCk/f31VYUYL/eA429UAq2tFp2ALv8QjG6zbCARhmo1lVDASKJhM/IuOgPGVK3RJtTWtuY9BoUyiyi3VtyGQHayL/x7sxcWTHGBLbE7D+VYTRaPmLaHG0uOMrBRKBcpk3K2iEiVBta4YP+L1bx/sGlnb7i0tS/Ub0cPYHt/lKsQBK5G70MAQP3Oa1hoycfHTw2AstI8oPdEPSNhpoNr5oS2WkNnNGrmDXJOXYNVqNnvYbvc4lD7HwEAAuvKZuOR1gC+AP3iRm2jTSAAOAN4AgIBwG5abSBFo5Jga8rqo8LVdMuBTR4vlwapKsAxv1ISlJODZ/HcmcpybhQ6W16GIOBG79wNY1OzIaJTBpOQhNv8STl9j7pTRzFmMQCAwoYk2nmJ9y6Ll1XkuDJgw0PlcPLt3pCTZwcqA4oqgMNfz9csJA2YTTCU7YwWXNc2Ha2vbasXowkAWAwtwbpKAiUmlSac1kn9nljsgx9QEZfcnAsd41O5EzLMJlaza8dizRfCOEx7/yPiXBwyUasw5RGG9suGPS9WARzoC79+UQMXt/WB+h39ZeUXcmnHQAaBi9toRfkQLgueeu8aGNgrH1pGpUtRCdkmzEjBdlf+TgAwTGMGlPD+hwBgudIBwBKsltwsE63dQAFm1yVBgvMMNgMAGpAxIw9V9seF80ahLKlN+3RpQmYh7Cwvh++qytXSoNojUCEAgMuE5AWQ+MrgQoUb9vt8MDEtD2Jisnj8lzPzMcF5EtWpvGg9IPmFWmCzeAdei4gMKcuZde7BO6gT0PFhC2san/dPRSqbivWJR/9nvrwLb9URVNhNCVDMOtmMHHzGOjUBQIuQbt3nTPXCXdO9EB6j8BWQ8mcJIIy2BwBPUDozWdFoJJfGglu2d0jxKa6Y0YNyoW59DSv/fzZVQf22Xuj6IwBs76sRBACUi5QT2DEIYN8Q+Grj1TBxeDF0SMgSJb9YZ/CdDwHMvQaPRLvGvhmWZWPfwOV2NpjxA17xZUBT9zxgS0qQH90W5L6hHGIx3SBk8gMEaxiS2XHUBZFEKd4+Q7olMx+OVWDMT6VBZbGIr9w/MER5AAQIqhBQtyADAYLCqZpK+D/tfXeUVFW6fQECXdXEhq4qcm66u+p2Qyegc040OTdKgyBJggkHUFEeIIqIPLOOigpIFgezoxKNiAFUUieyzsi8935rgjPI7Pede29V33BOFW+98S34rfPHXlXdVdWh6n77fHF/9yQOQBevL9JlyX+4LA06gdO+QZ3HctpYhnrYadq2U5w6Tdg82qrvr9hKYdzKAM+odBc/0qZ5oDT8XO4QixJaf98Y59Lf26ZjvKN1R315C9e1VkweoMvtE8TT2tqzlt5EVZO/T6z/sdULsvBfHw4lt78cP+8uxKV9rNxYQrcsBNCxv5RIgZHAYPxtTzkZ/wjU7arA1LFpaOWJczRhSsNeDgGaOh99lrDKHoo2XKN+4W5Jly38tapciTc48fYbXEMEwBehjBQJbuiGE+kWN0mYLzxFrIArEMU09ZUz8RBCdHSsY5E/GeeKC1BNJMBEQtQQwEAANZZSIfu6nkKHk6WF+PfUdPT1xt3ZRCWqREcrjzleFwuf+ISryFhdu2mUNl0nOlUiPA09Feb/V9HfZ2MXn0iDUeG7vKIEp2C9u1W5phmFRk31wR6zxFuDLmGETTDWZ0uYspM/qmuSw+GMdaSkJFBoVIg/f0gG/Xk5/vkRazQq0UEGTyTwj70a1Pv0vb/tLcPlT8px5vUyLJ6ZgUh3rCoy6vKYeylEiVS7sYu7LBv+7lATsWKPwsWtLplDjat3HNjDaxLxcRdpBHbQB+b3eVr1IQcgBCO4Tq7SkC/o+gfcT+PwCPMCGtGF2s0b32OpkqKW/E7nsRHhdDX7Xx3oFCxglQENtTpOFlDoUJKH6uJ8vDQoAxV9ksEu+kDDUGTgfTCuro42bB+K9hkUkQNVC63HwBlu47Jbq1s73dZFqr6QqjMRIUp8ZsELy+46D3+4yGWQvDJJkYWQjOcRgPl90voDWqtuf4LaK5GfnYQ3HyvCLxTjM8n0y/uL6YQvxuWPSnD5QEmQCC4x499bjL/vZdoLRAJ76HkfDcWTi3IQ3amvevKz3xPptTSNCda/G8kr8P+ZQi9PqGUeRoJXuGQpmhi06w9eiwQQ0O4zLVD0Nbii0eKJvoZ5ac5mVLe9zdY6tOISEIDLQgCq/j/dNmaKwu64xksTUnCMSOBCfiaOscEhlggkY68p1Iw+QAJ1hQw5OE7ewLniXPxYXoA3szIxlcIJD7mYDrVpSFEv5EjT/22QE4s2lp8UOwFwF3wqQdEOo6JPcALNY7yg7Z9NBGfyzyZCGdTSN/cLOLlaCD5bsssYuwvdWk4yWDVMVt7rpDiaRWtDPW06xDomDk/C/ufZbsXB6vKUn/cWkstPbv8BhiKVAP65XyOCyywXwAhgT5H6vUv7BuPlZblIUBQ4IvuqFYRISzfp/5QAbCe/1b23Coa4tZ0EV04AyjVIAIIykZOn+uMxt/1yXSHrKRSmgYjbJxBmFt5UmmTiEWSMLBx4oN8AIoEcnCkwnP6FDSc/M/xanQDqi3JQrT5GRFCSgyNFubg7IRlxHeNXt6Sf1ygqjsIMQe+4teXW0iHp4unzBY3MKiOl2Bt8rlBQhRdfmvfYKYIhIsXmptpdV/7OSGN5KyIwUal7BY42TGsgzhETH7fl1kmJ+PGtInWy8Oc9eXSyF5DxMwIgw99PHsH+ItUbADN+RghqPqBI3bv4193l2LG6EHG++M8czt6utp0ThQNTvJ4WlygE9fCHhILt0qJFHyEagay9M9b3+ZogAKdA1JNfs+edLvaOKFG9X9gfwJkW4+q5c9ouA1l0piq8tF8aqovyyfiz1BO/noy8voiMXkWOfmtAYZbqJZyg558mItiZno7ybj60bhfjaNpeczsjLDMMVtFHHglYCVCY7/CE2f3nCe1iOjkdnQ2fkSIIxyyTiB7z1idTU1KIhpmAlFhAzMMZ3ceRkxGL11ank3EXqItUft6TQ6c5U1MiqB5AoUoAQRIg49cIgIz/oyI19t+5pgg9+8TNcrSKVTc2OTn5JqPkm33TkMKp7/NVoYQ9LW5zI1PoKVpF0Aqs/MtL9r96COASZuQVgdiBYmknNs8ZuMJNUlmWeDjd4QmE1zrM4upmHiYqGue4zZ+K6tIC1fDZiV/LDL2YiKBYO/3rirLoe1nq9423p4uz6DVZ+IRCiFVJKUjqGHuxSdsYXWHInnxyGgQ2IjzWEEggf+YJMSPP88pCjtr6bI9HeBVTW7e9TdfgDpt6Hoz/j9/0//AueNaEw3oc1NxJy96OzEEKNizPxLld2fjL+5nqyrTL+3LIrc+l2D5PxS/7Al4AkYBKBIUqCfxMbj9buMoy/+vvz0e3PrHDm7TVVIqC8/2C60A1dq8SHNF1hbgGw8l02TovBcly02JdqxclLL9ezQQgiNF5LBfBIQW73pv9uS6BCytqrbQKdjYIlyrcvylC72lvxPYL0Icz25+Cr4vzcJ5O9Ro65avp9FcJIGj0BPq6tjhwm03PyVRJ4EJpNr6n+69lDsJ9/dOQ0T0B10X1dTTWu+ZaBicGG2bDgzkAwTQZb0tyhFtwcrhDS62ZL0L9PfAGDEHhjrjaE4XifgHbZ+ANDNsEavtsp6Mu253g/2nlrYPw6fPp+Aed9jiYC+zPxs+7c9SvL+0hAtijEQDzBC5RKHBJDwcu7SmkmJ88hUMVOLOrBMvmDkJMvLKZnfwN8mK+MKGQYnjv9feA4wkYG73Mk5eKKSQKN5/C18xQbLZwTcwCOAXyUcI41m1x8b1iArB6BpHBIRpzWcm+S90aSytBY7EamRER+vNZi6+DTmymDTjDl4qPC3Lwx7I8nCbDry7UjZ3IoLY4APq6JLuBBAgnmCdQkoWLFRRK0GNbMwdgupKM3p2VSke7WLVa4PQm6COxumdgcf9tkti6S84nAHu4wBNosROA4bVcAjBc3MKynt+iYMsZhQ0QQAddsLNtrKNjT1/ricOTsePhTPxldyEZcT6wj+7/PgN//zBbN/4czfgDBLAn4A3k468f5JPrz15XhsOvFGB+1UBEd/U5WMKPyXkbV4q5uKTa8H8HrgsXhwBcFgKINJRPwxOAoVHKYzyAFJPatJMbclyLBOAJoYTCCw28ovXO1m2sfALgu0uiZJrVq1A4s9j6oA5dqGz8V+0Y9KXhvVwtDDhXSu4/GX0NM/wSK7JN96tLNCKoLk7HxSE5qK4owMpk5g0oiKafz0IORjTXqZ6ARgaRvBPHQlgRJi+Any+IdIfu03Dahrj89mEt9TaBSwAuyxoykzQ6Z9w7OKqtu9rRXeMdi25Kwfl3yHX/ppgMOxt/+yAbf9+dq96/tIeJiGSbPQD1lhFArvo8tmIdn5fi+LYiVA7tp4p6XBflc0R1TjARfzgCcJmIz54LsDafRdpIVglxgvMmZJWg1+E0jcGH7kO4NkKAkDGnff45IsRFaUuKhRmvDOV+OQUJF5foVDDMuzem0yq7h4L1GRmoLc3DKf20r2EgV7+2VDP8OkYOdL+uREfgsbIsFXVl2Tg1OJdC1VwsSUpDShc/osjLYKIYzb0aITRMMCrcmN865hxh1ZvT9Qms71eECG6Fm4Ay1rvtunXiDL+TO97dEF41c2uGNjA9BZ+9REb8TT7+8gHTQcjBLypyVVzam6MRwW4iARUBIqDnEP5BHsLlT4rw9cYCjChNREuPpuTcsqM5yRsRYnS6QZZLEYSronyTVQnKL8jghxIENTwv+LfYJ2b/1V2A/zceQAjj5O5YF+URBMqqYRMxQhfa/IGHJRrdyJqy2QFCTCf/3LsTUnCSSOAsGfsJivGrVWMPnP6a0WvIQX0ZEQJDOT1GqCecoa9PEREcK8nAp4WZ2JCZjqm+JHR2x17HlpQ21uvSLXW1nEAvgaiPPDAXYNNBMKC5UWhTEI+aLja3QQhEIM5pPO1dwVOUTt4OiYQE/YL2mSTUVa0CekwNxaLiHGvuTMfP+wvJuLN048/B5X25KjQSyA6SAAMLC34mL+GX3UxevAibVgxC/8RYsLZeVVhUH0oylSktmX+nQOLbVgFw85fCCtuybZ7TlWli2CoTv/Jm4F+dAEKfuvbEUciVX57/DRT+7/SEXn/Fe5x1DF7HBl1Yw1AHX6NJsf3xYV42fqwgb6A0C8eKyM2neL/WcPrX0/36Mp0MyrT7DOw59aWZuFCehZ8qcnC6PAef5GfgFSKCu8grKOmdiGi2nKR1jMPB9O3ba94A64xjM/DsYo/0mDf3Oi2KulYjb27Z3CRUo3XzRU2suvdq7qJDP4erY6IjsmN/up+oqvI0bdXd0aSZ+9ZmbfuoUuGuzv3VmD8QqkXoIQBzfRu1jnMk9vfjzUfYQtBCLdbfm9tAACoJMFIgoyfD/8t7mWpJEF8Vo3p7Hu66KRl9+saubUI/hy1gaUgy8tWRQ4uOWuNx8dqufxnc9vsuj98mCXZNEIArlLGHO2E9/CWV5jfcJ2ygCKeyEooAuGOfvLn0aDqR9f70Ru3jHc52sY4hvfvjuYGD8B0Z+8UheThDRFBbkql6AarxBwkgSyUBlQDUW/IIiCxOEk4UZ6qv+WFwNv5zRCFOUnjwu+yBWJGaikn+ZOT36Y/4rokvtGLrzlRCiNVyBnoLNZPWaunVkl2RXn5zVISxz8HqkodauaY/puYlGMjIGVThD3oPItrGOJq17Olo7Oza67pWvR2R3dIcUcmD4Smdik5TlqHH/CfQcdg8NGsX52hOf7OrQ4KeCNP+xlad2IXYu/GsyiT8v31Fqpv/i278/9QJQI31P9AXqR7Mx5/ezce2lYMweXQKWnXoS69nI70J+v/u486MiAnA2Iui8MuZnFbeK4XN4/BySn1CAm4ggEhLqfaaIADeuCgvSeIUSlBZL0Qft5nIPrzBK9v4Q7t91g/cw9czYPMLkYwIPJqSD1s+0beT/zf3JA3Ah0xItDgL5+lUP8PifTLuepPRN9zXcgTacxhqiABO0veOE6rp9ReGEKGMzEfdqAK8S+TxSMYATEtMQnYvP+K7Ky936ZIQHdVRGw9uwurnUfGqZ8JIoZle5VCTWUH4DfcTGlxNFmIYQjF2P4DIgCvKGpiYATPZrNZ9HE1b96b7fVUiaNV9APFR7pS2SRXwFE5Bz8lL4Vu6CSkbjyD57R8xYPef4V/zLly9srpEqFr7RskrtrjT52jSoq9DSfBd3kKuPD4qAD7Oo/i+IQTAfsKnBeQB5OHwxhwsmzsQ3XvFDmVZfpYvYWKp5uqGsXdB1NzjN1VUQo3yWpt5XG6eWImg6mGpori8oUNfUf0/0nMN6AE4uZNUIl2/0Ft+RSufxfVRe5mGF5PZ+q0F+gLcnm1Oc1Oknh9oTgbSv7Pv9Jq0QfiG4v5zZMSnyMWvL83SUJYV9AgCxl9Hj9eR4bNbLTmYpeYIaskTqK3IRg2RQM3wHNSPohBjDHkXE4pwrLIEbw3NxarcdFQlpyEzJhG9O8VVtnfHkncSH6yQMBJj1Yvm6sBQ4FZR4WSyYtGKhsDFH90w0BMRGCgKzO2zGX5V818LM1p0TXa0TyjY2q24CvFTliBlyfPIW7cfxbtOIO+NGmS+Vo0BO08iddtxDHjzPJJe+Q7dJt0HV+ckR0Sb3rryb8NQFKvRO1r0cpTm+fHn3aVk7Plakm+fbvwH8vHnPaXYtDIXGQP8aNImxrw30BA/80aJnWEmRUXlat6IunkhinnmgWvY1tkWd5hwy23fPWjaQ3D1EoAg+xlSZME4BmoQxxBuV/UJEiLhSya2xRnucGIl9rKlk7MI1KUTQDNybxncdFFOiOmH3fl0gg/LV117drrXlhEZlGmE0BAKaCRQayCAOjL+OjL+OjL+uqE5qB2ei1NEAGfG5uHchHycrSxEXWUBjlfm4Qh9/eXEIhyoLMXWUYVYlp+JiSmpSCdS6ObtG+NqQ655yx5qdx3zVFh/fWOWT6BYmWnxs+27DGzGvgmFFWxKjoFp7Dla9HQ0IZeeXXzRfQb27pNegbSxM1F4x4MY9shmDH3uHZS9uBslGz5G6ZaDKN95GGWvH0PRruPIf+04snceR+arJzBoZzUGvXEayc98hBaxueOburp0jOzYzzARyjT4Wc0+1tE9Rpm4eWUm/vo+6/rLUsMBpip89o0yVI1MRIduzINIUN/nwORhuE47G/FbxtHDre2261Ta6/ORQc1+/rCQTenIkujjjceLWuqv/mEg9xXMjlt3uIueGypx5+GtibYzKa9VmauSw+1b8NknvAQrn1uoy0f82kZhOi1zeyTg4dQ0HCnJwX8MyaGwgFz84gwCEUKpZuyaR5Cl5we007+uPEcjgQABjMhFLYUCtaPzUDNWAyOAszcU4MfJBbg4tRgXbyrD6WmlODypCPvG5+MNeu6m4Xl4tiIHa8jTWFaYhYVESHOzMzEtMwMTM7IwNjMHo7LzMCKvCMOLyjCsfChGDB2NMWMmYuKkqaiaPgfTbv0NZixeihlLV2H6g09g+pPrMWPDG5ix8wCm7PoClb87hNE7D2Hkji8wbOvnGLz1C5Rt+xIlOw6jYMd3yH31KDK2f4f0109hwPaT6DRsHiI7JjbMCrCLPloLNSLciapnUpztx5/eoTCgZjB+eCMPv707DYOLEtHCE0tEFqd6Jy076uGJdQ8fTzbOzZ+ZcHnCDIq5xUrP1vAykjOf4bRMQgo3SvNGp4XVrGuGABRbUinsVJ7nygnAxa03WzX4zEIhtt3xIQnAZ9DV85mHdXgunbthqUVLfZbAERXn6NHBn3aTPwXrBg3Al0WZ+HFwLn4anIPTpaxakKl2BtYFwwIzAdQzL2AY3ScCqBuVj7rRhLEFqBmXj+rxBagmEjhZmY8T5AkwVBMhnLqxCBeICH6aUY4/3TwEF+cMw4XZw1A/eyiOzhqCQzOGYt/MoXh31kjsmjMOr95yPbbecSM2Lp6Jl++dj5eX34n1q5dg4xMP4pV1T2Djphfx0rZNeGb7Njy8dTvu27QDd258FfNe2omZL+/C1A1vo2rje5i4eQ/Gb9mP0Vs/wfBtB1Gx/UuUbv8GhduPIHfbd6onMJDCgZRH3kW7AaPRJLKHWjVgCseRnkRV468FeQVNohR1sceaBel4aXk6Zo7rj5i4+PUOZ6/WrLynJfp8JhGT/xEBBMbPTdebZVCH5+XZ1r7zpjYtIeSvQADXQCMQR0SCw7hOwUkdthznEb059nZLp2imm0MA/F13/JjMplXPWQTKTgS2Qqwx25BDrnVMR//Nc5UUvJKRrpb6WNPQD0QGF8jYT5Xq7cN6/K8aP5HEKTq964cHCCAP9YwAxhSgdizdEgHUTdBQO7EQtddrqCEP4CThhI6jVcU4NqUUx8lDOD6rAsfmDsf3t43Gtwsr8dXdVTh03zR89m8zsX/5zdhz/zy8v/JWvP3gArz20GJsWXMv1j+yHC88+gCefnINHnvmcTz83LNYue5lLF33Cu56eRsWbNiJWzbswqxX3sbUTb/HpE17MGHzAYza8gmGEhGUb/sKxdsOI58RwY5jyH/7LHreuALNvcn0PjHDJ3g1Aghm4IlEu/T2p0a0pdClaY+BTaPovWTtvNwOU+XKymxGKbRofnJPqMPH6eJzca41awcpt2nNLQ6JQ5Usw4rjXK3jwDx3OVgHtgyzcLe/ihp0uLVb/lRgUMlVENOFW6nt9IgXbBh74YNKO4GuRsMHyybRmpBH0K5djGNIrwSsIyI4UpqrNQmR8Z8u08AahJjxq6CwoT7oARBGMxARjMlHPZFA/Tgd4wuJCLS8QN31RaibVIj6KsLkYtTeWIJq8ghOTi/HidlDcJQI4NtbR+HwgrH4auFEHFo8CQfvqsKnd0/Bx0umYv+907F76Wy8v3w+3nnwDrzx8GK8tvZebH18BdY/tQrPP7MWT/32STz63G+x+oV1uP/FDbjv5c1YRGRw6/rXcPPGt3DTK++havOH5BEwIvgUw4gIBm8nIthxBAWvHUfGUx+gy+DZaNaWbTXup5EAMyCLVqKTqxOphMziu3ilX46+v5MXV7tDLVKxt2PztA5couUwbrFikO16d/Pa038d/KpbgYVTeUYd+BC1+whvqB4CxSBgqfDHZa8g+WgSJ7GUCG0hhWFazmlc1Mhd02VuHGHrxa8jb4C1qDKNvg4d4h3Z3fxYkZSCgyV5+OOwAvygNgOxTkEKDQaTN8AIYGiOFgYMz9WIYGSuWhFg3gAjglNjNdSPK1CJoJ6RAHkEdeQN1DMimEIkMLUENYwEZg7GcQoJjs4foXoBR+4Yi2/uHI+vf1OJLxddjy9UMpiMz5ZMw0dLZ2D/spux+/5b8HvyCN5+eBF2rV2CbY+uwIbHV2HdU2vw7DOP4vFnn8IjRAYPvPAieQUbsfilrbht/U7M3fgmpjMiYB4BhQZjtnyMoZs/Q9GmL1D2zmn0v+sFtOg6UDv5o/mHSIRwapTTV29ZwGlMxrnc9q1CLpFLHrbDVOFm/G2Pu0NJhNkbqnjTluGS61flXgD+m+mz96K7RQMninlAwtatpnCNVTgaLEo+imbsrfJLboXjERgIyGMW53TxNhwFZMD11zZhq7Pbse04sY4enZRBeT0TMdOXjCcHDMT+wiz8YUQB/nNEHs4MyVKJ4AShmoigeliumhBk3oBGAlppUCMBiv9VEsjXQgMignpGAlXkEegkcJLCgBOzhlAYMFQlgaPzR+J78gbUkOD2MTh8xzjyDCbg64XX4xB5BQfvnorP7puOj/9tNvatmIcPH7gN7676DV5ffTdeXXsftjy6HOsffxDrnnwYTz/9KB4lMnjoueex7PmXsPj5zbht3XbMWvc7TH3xLUzZvAeTd32B8TsOoeiZ9xEzcSFadEttWBBr7eHwisRjREtgzDE8r3rjDJXc84Sf3XcJVI/EFStLP0mYEXV+i7rfvi7sqiUAt0gKjE8A9i4+8RDFr0YAIdVxzBNa1mlCMwEY3TfLCm235t4aFWNb6Pcbtfer5bkIIgN/18Rdo+KScG9SGrZkDsTX5A38NLIQ/0Vk8BN5AeeGaTmBmmHZqCYiqBmp5wbG6N7AmAKNDNSwgAigshCnbmgggRoigeoZZTg5azBO3FyBE3OG4sTcYTg+b7iKY0QIx24ZhaO3j8W3C8bjMHkGXy++AV/eMxmf33sTPrlvJg4sm4M9K+aTV3A73npoIX635h5sW7sUGx+9Hy88tgpPPbEGjz39ONY+/wIeWr8JD2zdhXu3kDfw9BaU3fXvSKpaiG55lWjbJzPB6VUMK8cbOvBcbk6jmJuzQNO4R0Kg0ReaABR7fM5ZUGuVPA9Zz+fpAfIWgXD6FKy5L5PK8zUxDWhdH23pqjO1pLpDzQ34TB1PvKk967ivizcaLGoksqzA5msRcn5viPZhk/il7QO1N6IYS4fqiis68RqxNt92cY7r2sQ4krrE/8cdRAQb87Kxh7yCL4szcIw8gbMUCvxxZD7+QIb/A3kA5wlnyCM4PVJvFlK9Ai1HUMeIoDJfDwcYCRShdhp5AzeVooaIoHpmOU7OrsDJm4egmnCSwoMTc4fj5HwihFtG4uhtY/A9eQXfLpygEsGhxVX4/J4b8QmRwYGlM7F3+TzsXnk7Pli9EO+tvQfvPL4crz/9IDY9uRpPrl2NpQ8+hNtXPIQpi5Yhd8JMdIjPWelwdfc2dnVvzToC7Zr4RsNT+L0ktoqTT7wglqPPb5UD433P5eFUBThNZzzNfu5iD2sLsqjJzHKQmMKWayYJaFmV7BIu6vCF3QIsEgW1l0Msgh8cNdXQMwL2uXv7axVxElCoRGTNH1hnwH0NEmTGC8SrTes1bdfXwbQE07r5McWXhFUDBmBXYTa+HpKPE0PIA6CQgOUHTpFXcIY8gjOj83GWQgIVjBhYeDCeQCRw+voCnJ5EHkIVeQVEBPXkDdRNI0wvQf2MUkIZ6ogQ6sg7qJs9GLVECDVEBjXkFdRQiHDyjrE4euc4fL+oEt/edQO+Jq/g4JJp+HjJDOxfejPeXzYP795/O169fyEeW3Q7ZlVNQ27hcHSKGVDRvH2Mo2nbmOAmYZdXscmEmYzdq9javPkKveK8j6gaYFb35Uz9cWJ6p0gDkUMUzlAJQOH1zNe8cAkOpWsoCahwYxmj7BZ3Ek2olhq6DGht8eXFUC7BrHuEaSY8nC67wmkiUYSDIi7rjnnrcA7nPWimqxM3idZe14r+tvYdFHUCMbFz/JfDYvphQf9U/DYzHb8vzsaRYQU4P7YEF8cX46dxBfgDGf8PY3JxYVwuzo/PxdkJRBCV5ClUEiFMJM/gBgodqsg7mEz3CacZMUwmkphSiDNTCdOKcHZGCc7NKse5ORW4QF7BhdtH4vydY3H+rutRc/dkfLbgemybMRYPVQ7HnCHlKEvPQVxs6oEOXfs52nXur5bu2JqzZhTeNGsfp953msaRdQL0WrX2fHzZLM4YsnHZicsTZpEMxxs0Z/X9QkEUe05AEXjAIfQxg5qD5p8d4eUfSrwW+6t+MYhLNEZqYbtQI6iihohQyxecItfKVsLxC4c2nMLMrlHG3CxlLdqIE3qU2SxQoRqA1/B9b4M6jUsXB2msJg5ZT0Gc2lfAXN8OHf2O2K4JD6R2T0RezwQMj0nEFH8SFiSn4YFBA/Fs1kBsK0jH26WZ2Evhw0HyFL6j8ODEhALUTyQjryrCucnFOF9VjLOTinHqhiLUkKdwjDyGr8blYd+YHLxBocUm8jSercjFqpJs3JGbiaqBAzGEwpMcJRVJsSmI6ZW0ihl9i8CkYss+qnBKM93Nj1TlzpgugM9e3uImWP2hZbVDtOk63aGXyIjadXkNZqZKAid84236sWX7r6CT1Z6PUMQ6kFczAbg89qWGfOltxeTuBXTXeATAJRheacXjs/8MzhvKL+fY67y8JSS2slIIAnAJPQLFtCM+uATEq1gIwJxIYjoELYPiIBopsHFktpVYJYWWuuFFxTqi6PGeXRLL+nVPrM/u3R8lfZMwPD4J45UUVPVLw7TkVMxKScWc1FTMS0vDfMKclDTMJkwn8rixfwomJqZghJKMInpdRmwS+vXud7FX14QxUd54R+M2MeoKczbC62ilzxdExatrzJiht2RNOx200WRzJ6bPXrd32xWggq41p3nM2nDFKzmHW1lv/R1XTgCitWp+275L0cJa1xUSgIvXRXhNrAd387928kqFOgFYL3inpQOLJ0rh8vCFLp2hevYFk4tGKe6g8XKbSAxZfatIA2eXG0+cw/jeBAnAbVCh5YQovK1Jaiejx6caGSOFVuqtpiXIfgYbB2aKQo2iNa1BjSjiVWN1tIl1qIZLhKGCDf4wAmHfa0WPtY7TnhvlU70O1s3YhI0Y6x10Lej3MFESVZiEjL2VV7GsRhfExIKe+gie5LuFAEQbesIPgBk+M5s3qoSVknNZVqFzV6QJcg+hlqiEajZycluP7bmzq1oRKOyEViiXSNRrb11vZQ0jOK27V5ZjsDwv1ACTRxFq9JlEHDg/n6eNF2F7nhIko4BOn4uz+NMoCR5hWeQZaTCOSH2+P1JvTw6Iehhn/lt4A9CqEiq8ASiq9xEQFo3kZc3dnCrHlapDBRKC1k1NHKMTV3KsY7k8vX9xPim0hLp9s7VT0OZrzfPwd05YhWgV22cfXmDkavYAJCQkrhnIN0FCQhKAhISEJAAJCQlJABISEpIAJCQkJAFISEhIApCQkJAEICEhIQlAQkJCEoCEhIQkAAkJCUkAEhISkgAkJCQkAUhISEgCkJCQkAQgISEhCUBCQkISgISEhCQACQkJSQASEhKSACQkJCQBSEhISAKQkJCQBCAhISEJQEJCQhKAhISEJAAJCQlJABISEpIAJCQkJAFISEhIApCQkJAEICEhIQlAQkJCEoCEhIQkAAkJCUkAEhISkgAkJCQByDdBQkISgISEhCQACQkJSQASEhKSACQkJCQBSEhISAKQkJD4/w3/DScBtymvFDjQAAAAAElFTkSuQmCC" alt="" width="58" height="58">
    <div>
      <h1>Haruhi miner <svg class="ico spark" aria-hidden="true" style="color:#e0b13a"><use href="#i-spark"/></svg></h1>
      <div class="subrow">
        <p class="sub" id="sub">connecting…</p>
        <span class="pill gold" id="minebadge" hidden><svg class="ico sm gold fill"><use href="#i-zap"/></svg> Mining Active</span>
      </div>
    </div>
  </div>
  <div class="pills">
    <span class="pill ok" id="onlinepill"><span class="dot ok"></span> Online</span>
    <span class="pill ver">v1.2</span>
  </div>
</header>
<div class="grid">
 <section class="card wide ask" id="askcard" hidden>
  <h2><svg class="ico"><use href="#i-chat"/></svg> Ask a model · paid from this wallet</h2>
  <p class="note warn" id="askoff" hidden></p>
  <div class="price" id="akey" hidden>
   <p id="akeytext" style="margin:0">Pick the wallet file that holds this address's key. It stays on this machine and is only used to sign the questions you pay for here.</p>
   <button type="button" class="primary" id="kbrowse">Browse this miner's files</button><button type="button" id="kupload">Choose from this computer…</button>
   <input type="file" id="kfile" accept=".json,application/json" hidden>
   <p class="note" id="khint"></p>
   <div id="kbrowser" hidden>
    <div class="xline" id="kroots"></div>
    <div class="xline" style="margin-top:8px"><input type="text" id="kdir" style="flex:1;min-width:220px" spellcheck="false" autocomplete="off"><button type="button" id="kgo" style="margin-top:0">Open</button><button type="button" id="kup" style="margin-top:0">Up</button></div>
    <ul class="flist" id="klist"></ul>
   </div>
   <div id="kpick" hidden>
    <p class="note">File: <code id="kname"></code></p>
    <label id="kpasswrap" hidden>Passphrase (the file is encrypted)<br><input type="password" id="kpass" autocomplete="off" style="width:100%;max-width:340px"></label>
    <label id="krememberwrap" hidden style="font-weight:600"><input type="checkbox" id="kremember"> Remember it after a restart (saves a copy in the miner's data folder, readable only by you)</label>
    <button type="button" class="primary" id="kuse">Use this key</button><button type="button" id="kcancel">Cancel</button>
   </div>
   <p class="note warn" id="kerr"></p>
  </div>
  <p class="note" id="akeyfrom" hidden></p>
  <div class="price" id="aterms" hidden>
   <p id="atermstext"></p>
   <label>Type <b>I agree</b> to accept<br><input type="text" id="aagree" autocomplete="off"></label>
   <button class="primary" id="aaccept">Accept</button> <span class="note warn" id="atermserr"></span>
  </div>
  <div id="askform">
   <textarea id="q" maxlength="8000" placeholder="Ask anything, or paste text to summarize, translate or explain."></textarea>
   <div class="askrow">
    <label>Model<br><span class="selectwrap"><svg class="ico"><use href="#i-bot"/></svg><select id="amodel"></select></span></label>
    <label>Answer length<br><span class="selectwrap"><svg class="ico"><use href="#i-len"/></svg><select id="alen"></select></span></label>
   </div>
   <div class="notice" id="aestbox" hidden><svg class="ico gold"><use href="#i-pig"/></svg><span id="aest"></span></div>
   <button class="primary" id="aquote"><svg class="ico spark"><use href="#i-spark"/></svg> Get price</button>
   <div class="price" id="aconfirm" hidden><div id="aprice"></div>
    <button class="primary" id="apay">Pay &amp; ask</button><button id="acancel">Cancel</button> <span class="note" id="acount"></span></div>
   <p class="note" id="await" hidden>Waiting for the answer. Validators check it before any coins move; this can take a minute.</p>
   <p class="note warn" id="aerr"></p>
  </div>
  <div id="ahist"></div>
  <details class="limitsfoot"><summary>
    <span class="left">Spending limits · <span id="aspent"></span></span>
    <span class="meter"><span id="spendpct">0%</span><span class="track"><i id="spendfill"></i></span><span id="spendamt">0 / 500 HRH</span></span>
   </summary>
   <div class="limits">
    <label>Most per question (HRH)<br><input type="number" id="lq" min="0" step="1"></label>
    <label>Most per 24 hours (HRH)<br><input type="number" id="ld" min="0" step="1"></label>
    <button id="lsave">Save limits</button></div>
   <p class="note" id="lnote">The wallet refuses to sign anything above these. Questions and answers are kept only in memory, never on disk.</p>
  </details>
  <p class="apiblurb">This box is the quick way to ask. For more flexibility, call the network from your own code, scripts, or OpenAI-compatible apps. See the <a href="https://www.haruhi.io/api" target="_blank" rel="noopener noreferrer">Haruhi API</a>.</p></section>
 <section class="card"><h2>Status <svg class="ico gold fill"><use href="#i-zap"/></svg></h2>
  <div class="big mine" id="state">–</div>
  <div class="row"><span>Gateway</span><span id="gateway"></span></div>
  <div class="row"><span>Miner</span><span class="val"><button type="button" class="monopill copyable" id="minercopy" title="Copy miner id"><code id="miner">–</code><span class="copylabel"><svg class="ico sm"><use href="#i-copy"/></svg></span></button></span></div>
  <div class="row"><span>Uptime</span><span id="uptime"></span></div>
  <p class="note warn" id="err"></p></section>
 <section class="card"><h2>Earned <svg class="ico gold"><use href="#i-coin"/></svg></h2>
  <div class="big earn" id="coins">–</div>
  <div class="row"><span>Jobs done</span><span class="pill ok" id="donewrap"><svg class="ico sm"><use href="#i-check"/></svg><span id="done"></span></span></div>
  <div class="row"><span>Jobs failed</span><span class="pill ok" id="failedwrap"><svg class="ico sm"><use href="#i-check"/></svg><span id="failed"></span></span></div>
  <div class="row"><span>Last job</span><span id="lastjob"></span></div>
  <p class="note" id="balerr"></p></section>
 <section class="card"><h2>Model <svg class="ico rose"><use href="#i-brain"/></svg></h2>
  <div class="big modelname" id="modelwrap" style="font-size:20px"><span id="model">–</span><span class="pill llm">LLM</span></div>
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
 <section class="card wide"><h2>Payout wallet <svg class="ico wallet"><use href="#i-wallet"/></svg></h2>
  <div class="walletblock"><span class="walletlabel">Address</span>
   <div class="walletline"><code id="addr"></code><button type="button" class="copybtn" id="addrcopy" title="Copy address"><svg class="ico sm"><use href="#i-copy"/></svg> <span class="copylabel">Copy</span></button></div></div>
  <p class="note xline" id="xbox" hidden><a id="xlink" target="_blank" rel="noopener noreferrer">View this address on the block explorer</a> <svg class="ico sm"><use href="#i-ext"/></svg> · balance, payouts and every transaction</p>
  <div class="walletblock"><span class="walletlabel">Wallet file</span>
   <div class="walletline"><svg class="ico sm"><use href="#i-file"/></svg><code id="wpath"></code></div>
   <div class="walletactions" id="walletactions" hidden>
    <button type="button" id="wopen" hidden>Open folder</button>
    <button type="button" id="wdownload" hidden>Download wallet file</button>
   </div>
   <p class="note" id="wnote"></p></div>
  <div id="seedbox"><button id="showseed">Show seed phrase</button>
  <p class="note">The seed phrase restores this wallet. Write it down on paper and keep it offline. Anyone who sees it can spend your coins.</p>
  <div id="seed"><code id="seedtext"></code></div></div></section>
 <section class="card wide" id="bondcard"><h2>Judging others' work <svg class="ico"><use href="#i-check"/></svg></h2>
  <div class="row"><span>Judging</span><span id="vjudging">–</span></div>
  <div class="row"><span>Deposit</span><span id="vbonded">–</span></div>
  <div class="row"><span>Being withdrawn</span><span id="vunbonding">–</span></div>
  <p class="note" id="vnote"></p>
  <div id="bondform" hidden>
   <div class="askrow"><label>Amount (HRH)<br><input type="text" id="bamt" inputmode="decimal" autocomplete="off" style="width:100%"></label></div>
   <button class="primary" id="bgo">Lock as deposit</button><button id="bout">Withdraw</button>
   <p class="note warn" id="berr"></p>
   <div class="notice" id="bdone" hidden><svg class="ico ok"><use href="#i-check"/></svg><span id="bdonetext"></span></div>
   <p class="note">A deposit lets the chain draw this miner to judge other miners' answers, for a share of each block's reward. It is lost if this miner votes dishonestly. A withdrawal comes back after a waiting period, so a bad vote can still be caught.</p>
  </div></section>
 <section class="card wide" id="sendcard" hidden><h2>Send coins <svg class="ico wallet"><use href="#i-send"/></svg></h2>
  <p class="note" id="sendoff" hidden>To send from this wallet, the page needs its key: pick the wallet file under <b>Ask a model</b> above.</p>
  <div id="sendform">
   <label for="sto">To address</label><input type="text" id="sto" class="mono" style="width:100%" spellcheck="false" autocomplete="off" placeholder="haruhi1… (another wallet of yours, or anyone's)">
   <div class="askrow">
    <label>Amount (HRH)<br><span class="xline"><input type="text" id="samt" inputmode="decimal" autocomplete="off" style="flex:1;min-width:120px" placeholder="0.0"><button type="button" id="smax" style="margin-top:0">Max</button></span></label>
    <label>Memo (optional)<br><input type="text" id="smemo" maxlength="64" autocomplete="off" style="width:100%" placeholder="e.g. an exchange's deposit tag"></label>
   </div>
   <button class="primary" id="scheck"><svg class="ico"><use href="#i-send"/></svg> Review</button>
   <div class="price" id="sreview" hidden><div id="stext"></div>
    <button class="primary" id="sgo">Send now</button><button id="sedit">Edit</button></div>
   <p class="note warn" id="serr"></p>
   <div class="notice" id="sdone" hidden><svg class="ico ok"><use href="#i-check"/></svg><span id="sdonetext"></span></div>
   <p class="note">A transfer can't be undone: check the address. Each one burns the chain's small fee. The memo is public, on chain.</p>
  </div>
  <div id="shist"></div></section>
 <section class="card wide"><h2>Settings <svg class="ico"><use href="#i-set"/></svg></h2>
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
const ICON={zap:'<svg class="ico sm gold fill"><use href="#i-zap"/></svg>',pick:'<svg class="ico gold"><use href="#i-pick"/></svg>'};
async function copyText(text,el){if(!text||text==="–")return;
 try{await navigator.clipboard.writeText(text)}catch(e){const t=document.createElement("textarea");t.value=text;document.body.appendChild(t);t.select();document.execCommand("copy");t.remove()}
 const lab=el.querySelector(".copylabel"),old=lab?lab.innerHTML:"";
 const title=el.getAttribute("title");
 el.classList.add("copied");if(lab)lab.textContent="Copied!";else if(title!=null)el.setAttribute("title","Copied!");
 setTimeout(()=>{el.classList.remove("copied");if(lab)lab.innerHTML=old;else if(title!=null)el.setAttribute("title",title)},1200)}
function paintEst(){const box=$("aestbox"),t=($("aest").textContent||"").trim();box.hidden=!t;box.classList.toggle("warn",$("aest").querySelector(".warn")!=null||$("aest").classList.contains("warn"))}
function setOnline(on){const p=$("onlinepill");p.className="pill "+(on?"ok":"bad");p.innerHTML='<span class="dot'+(on?" ok":"")+'"></span> '+(on?"Online":"Offline")}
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
function renderDeposit(d,judging){const f=v=>v!=null?(+v).toLocaleString(undefined,{maximumFractionDigits:4})+" HRH":"–";
 $("vjudging").textContent=judging?"on":"off";$("vbonded").textContent=f(d.bonded_coins);$("vunbonding").textContent=f(d.unbonding_coins||0);
 $("bondform").hidden=!judging;if(!$("bamt").value&&d.min_coins)$("bamt").value=d.min_coins;
 $("vnote").textContent=d.error||(!judging?"Judging is off: it needs the payout key on this machine, and VALIDATE not set to 0.":
  d.required?(d.can_validate?"This miner can be drawn to judge.":"The chain requires a deposit of at least "+f(d.min_coins)+" to judge. Until then this miner is never drawn."):
  "No deposit is required yet. Once the chain requires one ("+f(d.min_coins)+"), a miner without it is never drawn.")}
async function bond(kind){$("berr").textContent="";$("bdone").hidden=true;
 try{const r=await post("/api/bond",{kind:kind,coins:$("bamt").value});$("bdonetext").textContent=(kind=="bond"?"Locked ":"Withdrawing ")+r.coins+" HRH. Transaction "+r.txid.slice(0,16)+"…; it shows here once it is in a block.";$("bdone").hidden=false}
 catch(e){$("berr").textContent=e.message}}
async function refresh(){let s;try{s=await (await fetch("/api/status")).json()}catch(e){$("sub").textContent="miner not reachable";setOnline(false);$("minebadge").hidden=true;return}
 $("sub").textContent=(s.model_id||"")+" · "+(s.miner_id||"");
 stopped=s.stopped;$("stopstart").textContent=stopped?"Start mining":"Stop mining";$("stopstart").className=stopped?"primary":"";
 const mining=!stopped&&s.connected;
 $("state").className="big mine"+(stopped?" stop":mining?"":" off");
 $("state").innerHTML='<span class="dot'+(mining?' ok':'')+'"></span>'+(stopped?"Stopped":s.connected?"Mining":"Not connected")+(mining?ICON.pick:"");
 $("minebadge").hidden=!mining;setOnline(!!s.connected);
 $("gateway").textContent=(s.gateway||"").split(",").map(function(g){return g.trim()}).filter(Boolean).join(", ");$("miner").textContent=s.miner_id||"–";$("uptime").textContent=dur(s.uptime_s);
 $("err").textContent=stopped?"Stopped from this page: no model loaded, no jobs taken. "+(s.checks_pending?s.checks_pending+" earlier job(s) can still be spot-checked: keep the miner running until this reaches 0, or a missed check costs that job's pay.":"No earlier jobs are waiting on a spot check: you can shut the miner down."):s.connected?"":(s.last_error||"waiting for the gateway…");
 const b=s.balance||{};$("coins").textContent=b.coins!=null?b.coins.toLocaleString(undefined,{maximumFractionDigits:4})+" HRH":"–";
 $("balerr").textContent=b.error||"";$("done").textContent=s.jobs_done;$("failed").textContent=s.jobs_failed;
 $("failedwrap").className="pill "+(s.jobs_failed>0?"bad":"ok");$("donewrap").className="pill ok";
 $("lastjob").textContent=ago(s.last_job_age_s);
 $("model").textContent=s.model_id;$("backend").textContent=stopped?"not loaded (stopped)":s.backend;
 $("rthreads").textContent=s.running.n_threads;$("rslots").textContent=s.running.n_parallel;$("rram").textContent=s.running.ram_gb?s.running.ram_gb+" GB":"–";
 $("addr").textContent=s.payout_address;$("xbox").hidden=!s.explorer_url;if(s.explorer_url)$("xlink").href=s.explorer_url;$("wpath").textContent=s.wallet_path||"external address (MINER_ADDRESS)";
 $("wopen").hidden=!s.wallet_can_reveal;$("wdownload").hidden=!s.wallet_can_download;$("walletactions").hidden=!(s.wallet_can_reveal||s.wallet_can_download);
 if((s.explorer_url||null)!==explorerUrl){explorerUrl=s.explorer_url||null;if(ask)renderHistory(ask.history||[])}
 $("seedbox").style.display=s.has_seed?"":"none";
 $("setnote").textContent=s.restart_needed?"Saved settings differ from what is running: restart the miner to apply.":"Changes apply when the miner restarts.";
 renderFrontier(s.frontier);renderDeposit(s.deposit||{},s.judging);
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
$("bgo").onclick=()=>bond("bond");
$("bout").onclick=()=>{if(confirm("Start withdrawing "+$("bamt").value+" HRH of the deposit? It comes back after the waiting period, and below the minimum this miner stops being drawn to judge."))bond("unbond")};
$("minercopy").onclick=()=>copyText($("miner").textContent,$("minercopy"));
$("addrcopy").onclick=()=>copyText($("addr").textContent,$("addrcopy"));
$("wopen").onclick=async()=>{$("wnote").textContent="";try{await post("/api/wallet/reveal");$("wnote").textContent="Opened the wallet folder."}catch(e){$("wnote").textContent=e.message}};
$("wdownload").onclick=async()=>{$("wnote").textContent="";
 try{const r=await fetch("/api/wallet/download",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
  if(!r.ok){let msg=r.status;try{msg=(await r.json()).error||msg}catch(e){}throw new Error(msg)}
  const blob=await r.blob(),a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="wallet.json";a.click();URL.revokeObjectURL(a.href);
  $("wnote").textContent="Wallet file downloaded. Keep that copy private."}
 catch(e){$("wnote").textContent=e.message}};
const MODEL_NAMES={"pouw-cpu-8b":"Qwen3-8B","gpt-oss-120b":"gpt-oss-120b (large)","tinyllama-1.1b-q4":"TinyLlama 1.1B (tiny)"};
const LEN_NAMES={100:"Short (~75 words)",250:"Medium (~190 words)",500:"Long (~375 words)",1000:"Very long (~750 words)"};
const hrh=x=>x==null?"?":(+x).toLocaleString(undefined,{maximumFractionDigits:2})+" HRH";
let ask=null,quote=null,qtimer=null;
const THINKS={"gpt-oss-120b":250};  // models that reason before answering: shorter limits cut the answer off
function estimate(){if(!ask)return;const m=ask.models.find(x=>x.id===$("amodel").value);
 if(!m){$("aest").textContent="";paintEst();return}
 if(m.self_only){$("aest").innerHTML='<span class="warn">'+esc(SELF_ONLY_TEXT)+'</span>';$("aquote").disabled=true;paintEst();return}
 $("aquote").disabled=false;
 let t="about "+hrh(m.estimate[$("alen").value])+" (you pay for the full length, even if the answer is shorter)";
 if(THINKS[m.id]&&+$("alen").value<THINKS[m.id])t+=". This model thinks before it answers, so short lengths often cut the answer off: Medium or longer is safer.";
 $("aest").textContent=t;paintEst()}
const SELF_ONLY_TEXT="Only your own miner serves this model right now, and a wallet can't pay itself. Pick another model.";
function renderTerms(t){const need=!!(t&&t.required&&!t.accepted);$("aterms").hidden=!need;
 if(need){const a=u=>'<a href="'+esc(u)+'" target="_blank" rel="noopener">'+esc(u)+'</a>';
  $("atermstext").innerHTML='This gateway asks you to accept its terms (version <b>'+esc(t.version)+'</b>) before your first question. Read the '+
  'terms of service ('+a(t.terms_url)+'), the privacy notice ('+a(t.privacy_url)+') and the risk notice ('+a(t.risk_url)+').'}
 $("aquote").disabled=need||$("aquote").disabled;return need}
let hist=[],explorerUrl=null;
const clock=t=>{if(t==null||t==="")return "";const d=new Date((+t)*1000);return isNaN(d)?"":d.toLocaleTimeString(undefined,{hour:"numeric",minute:"2-digit"})};
const shortHash=h=>{h=String(h||"");return h.length>12?h.slice(0,12)+"…":h};
function txHref(txid){if(!txid||!explorerUrl)return "";return explorerUrl.replace(/\/address\/[^/?#]+/,"/tx/"+encodeURIComponent(txid))}
function formatAnswer(text){const src=String(text??"");if(!src)return "";
 return src.split("```").map((part,i)=>{
  if(i%2){const nl=part.indexOf("\n"),body=nl>=0?part.slice(nl+1):part;return '<pre><code>'+esc(body.replace(/\n$/,""))+'</code></pre>'}
  return part.split(/\n{2,}/).map(p=>p.trim()?'<p>'+esc(p).replace(/\n/g,"<br>")+'</p>':"").join("")}).join("")}
function renderHistory(h){hist=h||[];
 if(!hist.length){$("ahist").innerHTML="";return}
 const n=hist.length;
 $("ahist").innerHTML='<div class="convo"><div class="convohead"><span class="convotitle"><svg class="ico"><use href="#i-chat"/></svg> Conversation</span><span class="convocount">'+n+(n===1?" message":" messages")+'</span></div>'+
  hist.map((e,i)=>{const when=clock(e.t),name=MODEL_NAMES[e.model]||e.model||"Model",problems=e.problems||[];
   const proof=e.verified?'<span class="mpill ok"><svg class="ico sm"><use href="#i-check"/></svg> Proof checked</span>':
    '<span class="mpill '+(problems.length?"bad":"warn")+'" title="'+esc(problems.join("; "))+'">'+(problems.length?"Proof failed":"Unverified")+'</span>';
   const href=txHref(e.txid),hash=shortHash(e.txid);
   const hashPill=e.txid?'<span class="mpill cream mono">'+(href?'<a href="'+esc(href)+'" target="_blank" rel="noopener noreferrer" title="Open payment on the explorer">'+esc(hash)+'</a>':'<code>'+esc(hash)+'</code>')+
    '<button type="button" class="iconact" data-copy="txid" data-i="'+i+'" title="Copy payment hash"><svg class="ico sm"><use href="#i-copy"/></svg></button></span>':"";
   return '<div class="turn"><div class="msg user"><div class="avatar u" aria-hidden="true">U</div><div class="stack"><div class="meta"><b>You</b>'+(when?'<span class="dotsep">·</span><span class="when">'+esc(when)+'</span>':"")+'</div><div class="bubble">'+esc(e.prompt)+'</div></div></div>'+
    '<div class="msg bot"><div class="avatar bot" aria-hidden="true"><svg class="ico"><use href="#i-bot"/></svg></div><div class="stack"><div class="meta"><b>'+esc(name)+'</b><span class="role">Model</span>'+(when?'<span class="dotsep">·</span><span class="when">'+esc(when)+'</span>':"")+'</div>'+
    '<div class="reply"><div class="body">'+formatAnswer(e.answer)+'</div>'+
    (e.cut_off?'<p class="note warn">The answer hit the length limit and may be cut off. Ask again with a longer length.</p>':"")+
    '<div class="metafoot"><div class="metapills"><span class="mpill model"><svg class="ico sm"><use href="#i-bot"/></svg> '+esc(name)+'</span>'+proof+
    '<span class="mpill cost"><svg class="ico sm"><use href="#i-coin"/></svg> Paid '+esc(hrh(e.paid))+'</span>'+
    '<span class="mpill time"><svg class="ico sm"><use href="#i-timer"/></svg> '+esc(e.seconds)+' s</span>'+
    (e.miner_id?'<button type="button" class="mpill cream" data-copy="miner" data-i="'+i+'" title="Copy miner id">Miner: '+esc(e.miner_id)+' <span class="copylabel"><svg class="ico sm"><use href="#i-copy"/></svg></span></button>':"")+
    hashPill+'</div><div class="acts"><button type="button" class="iconact" data-copy="answer" data-i="'+i+'" title="Copy response"><svg class="ico sm"><use href="#i-copy"/></svg></button></div></div></div></div></div></div>'}).join("")+'</div>'}
$("ahist").onclick=ev=>{const el=ev.target.closest("[data-copy]");if(!el||!$("ahist").contains(el))return;
 const e=hist[+el.dataset.i];if(!e)return;const kind=el.dataset.copy;
 copyText(kind==="answer"?e.answer:kind==="miner"?e.miner_id:e.txid,el)}
function paintSpend(a){const spent=+(a.spent_24h||0),cap=+(a.limits.max_per_day||0);
 const pct=cap>0?Math.min(100,Math.round(spent/cap*100)):0;
 $("spendpct").textContent=pct+"%";$("spendfill").style.width=pct+"%";
 $("spendamt").textContent=(spent?spent.toLocaleString(undefined,{maximumFractionDigits:2}):"0")+" / "+(cap?cap.toLocaleString(undefined,{maximumFractionDigits:2}):"0")+" HRH"}
async function loadAsk(first){let a;try{const r=await fetch("/api/ask");if(r.status===404){$("askcard").hidden=true;$("sendcard").hidden=true;return}a=await r.json()}catch(e){return}
 ask=a;$("askcard").hidden=false;
 $("askoff").hidden=a.enabled;$("askform").hidden=!a.enabled;if(!a.enabled)$("askoff").textContent=a.why_disabled;
 renderKey(a);
 $("aspent").textContent="spent "+hrh(a.spent_24h)+" of "+hrh(a.limits.max_per_day)+" in the last 24 hours";
 paintSpend(a);
 if(first){$("lq").value=a.limits.max_per_question;$("ld").value=a.limits.max_per_day;
  $("alen").innerHTML=a.token_choices.map(n=>'<option value="'+n+'"'+(n===250?' selected':'')+'>'+esc(LEN_NAMES[n]||n+" tokens")+'</option>').join("")}
 const keep=$("amodel").value;
 $("amodel").innerHTML=a.models.map(m=>'<option value="'+esc(m.id)+'">'+esc(MODEL_NAMES[m.id]||m.id)+(m.self_only?' (only your miner serves it)':'')+'</option>').join("");
 if(a.models.some(m=>m.id===keep&&!m.self_only))$("amodel").value=keep;else{const d=a.models.find(m=>m.default&&!m.self_only)||a.models.find(m=>!m.self_only);if(d)$("amodel").value=d.id}
 if(!a.models.length)$("aerr").textContent=a.models_error||"No model is being served right now.";
 renderHistory(a.history||[]);estimate();renderTerms(a.terms);renderSend(a)}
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
// ---- picking the payout key's wallet file
let pick=null,bdir="";  // pick: {path} on the miner, or {content,name} from the browser
function renderKey(a){const w=a.wallet||{};
 const show=!a.enabled&&w.can_pick!==false;$("akey").hidden=!show;
 if(show&&w.locked&&!pick)choosePath(w.locked,true);
 $("khint").textContent=show?(w.note?w.note+" ":"")+"No screen on the miner? This page lists the miner's own folders, so it works over an SSH tunnel (ssh -L 8765:127.0.0.1:8765 your-miner). In Docker it lists the container: mount the file in, or choose it from this computer. Without any page, set ASK_WALLET=/path/to/wallet.json.":"";
 const from={local:"the miner's own wallet file",env:"ASK_WALLET",picked:"the file picked here",upload:w.path?"the copy saved from this computer":"a file from this computer (kept in memory until the miner restarts)"}[w.source];
 $("akeyfrom").hidden=!a.enabled||!from;
 if(a.enabled&&from)$("akeyfrom").innerHTML="Paying with the key from "+esc(from)+(w.path?" (<code>"+esc(w.path)+"</code>)":"")+(w.can_pick?' · <a href="#" id="kforget">forget it</a>':"");
 const f=$("kforget");if(f)f.onclick=async ev=>{ev.preventDefault();if(!confirm("Stop paying from this key? A copy this page saved is deleted; your own file is left alone."))return;
  try{await post("/api/ask/forget");pick=null}catch(e){alert(e.message)}loadAsk(false)}}
async function openDir(d){$("kerr").textContent="";
 try{const r=await post("/api/ask/browse",{dir:d});bdir=r.dir;$("kdir").value=r.dir;$("kup").disabled=!r.parent;$("kup").dataset.to=r.parent||"";
  $("kroots").innerHTML=r.roots.map((x,i)=>'<button type="button" class="copybtn" data-i="'+i+'">'+esc(x.name)+'</button>').join("");
  $("kroots").querySelectorAll("button").forEach(b=>b.onclick=()=>openDir(r.roots[+b.dataset.i].dir));
  const sep=r.dir.includes("\\")&&!r.dir.includes("/")?"\\":"/",join=n=>r.dir.endsWith(sep)?r.dir+n:r.dir+sep+n;
  $("klist").innerHTML=r.entries.length?r.entries.map((e,i)=>'<li class="'+(e.dir?"dir":"file")+'" data-i="'+i+'">'+esc(e.name)+'</li>').join("")+(r.truncated?'<li class="empty">… more not shown: type the path above</li>':""):'<li class="empty">No folders or .json files here.</li>';
  $("klist").querySelectorAll("li[data-i]").forEach(li=>li.onclick=()=>{const e=r.entries[+li.dataset.i];e.dir?openDir(join(e.name)):choosePath(join(e.name),false)})}
 catch(e){$("kerr").textContent=e.message}}
function choosePath(path,locked){pick={path};$("kname").textContent=path;$("kpick").hidden=false;$("krememberwrap").hidden=true;
 $("kpasswrap").hidden=!locked;$("kpass").value="";if(locked)$("kerr").textContent=""}
function showPick(){$("kpick").hidden=false}
$("kbrowse").onclick=()=>{$("kbrowser").hidden=false;openDir(bdir||(ask&&ask.wallet?ask.wallet.data_dir:""))};
$("kgo").onclick=()=>openDir($("kdir").value);$("kdir").onkeydown=e=>{if(e.key==="Enter")openDir($("kdir").value)};
$("kup").onclick=()=>openDir($("kup").dataset.to);
$("kupload").onclick=()=>$("kfile").click();
$("kfile").onchange=async()=>{const f=$("kfile").files[0];$("kfile").value="";if(!f)return;$("kerr").textContent="";
 if(f.size>1000000){$("kerr").textContent=f.name+" is too big to be a wallet file.";return}
 const text=await f.text();let sealed=false;try{sealed=!!JSON.parse(text).haruhi_keyfile}catch(e){}
 pick={content:text,name:f.name};$("kname").textContent=f.name+" (from this computer)";showPick();
 $("kpasswrap").hidden=!sealed;$("kpass").value="";$("krememberwrap").hidden=false;$("kremember").checked=false};
$("kcancel").onclick=()=>{pick=null;$("kpick").hidden=true;$("kerr").textContent=""};
$("kuse").onclick=async()=>{if(!pick)return;$("kerr").textContent="";$("kuse").disabled=true;
 const body={...pick,passphrase:$("kpass").value};if(pick.content!=null)body.remember=$("kremember").checked;
 try{await post("/api/ask/wallet",body);pick=null;$("kpick").hidden=true;$("kbrowser").hidden=true;$("kpass").value="";await loadAsk(true)}
 catch(e){$("kerr").textContent=e.message;if(/passphrase/i.test(e.message)){$("kpasswrap").hidden=false;$("kpass").focus()}}
 finally{$("kuse").disabled=false}};
$("kpass").onkeydown=e=>{if(e.key==="Enter")$("kuse").onclick()};
// ---- sending coins from the payout wallet (signed with the Ask page's key)
let sreview=null;
function renderSend(a){$("sendcard").hidden=false;$("sendoff").hidden=a.enabled;$("sendform").hidden=!a.enabled;
 const own=$("addr").textContent||"";if(own.includes("1"))$("sto").placeholder=own.slice(0,own.indexOf("1")+1)+"… (another wallet of yours, or anyone's)";
 const h=a.sends||[];
 $("shist").innerHTML=h.length?'<div class="convo"><div class="convohead"><span class="convotitle"><svg class="ico"><use href="#i-send"/></svg> Sent since the miner started</span><span class="convocount">'+h.length+'</span></div>'+
  h.map(e=>{const href=txHref(e.txid);return '<div class="row"><span>'+esc(clock(e.t))+' · '+esc(e.amount)+(e.memo?' · <i>'+esc(e.memo)+'</i>':"")+'</span><span class="val"><code title="'+esc(e.to)+'">'+esc(shortHash(e.to))+'</code> · '+
   (href?'<a href="'+esc(href)+'" target="_blank" rel="noopener noreferrer">'+esc(shortHash(e.txid))+'</a>':'<code>'+esc(shortHash(e.txid))+'</code>')+'</span></div>'}).join("")+'</div>':""}
function sendFields(){return {to:$("sto").value.trim(),coins:$("samt").value.trim(),memo:$("smemo").value}}
function sendEditable(on){["sto","samt","smemo","smax","scheck"].forEach(id=>$(id).disabled=!on)}
function resetSend(){sreview=null;$("sreview").hidden=true;$("scheck").hidden=false;sendEditable(true);$("sgo").disabled=false}
$("smax").onclick=async()=>{$("serr").textContent="";const f=sendFields();
 try{const r=await post("/api/send/check",{to:f.to,memo:f.memo,all:true});$("samt").value=r.coins}catch(e){$("serr").textContent=e.message}};
$("scheck").onclick=async()=>{$("serr").textContent="";$("sdone").hidden=true;$("scheck").disabled=true;
 try{const r=await post("/api/send/check",sendFields());sreview=r;sendEditable(false);$("scheck").hidden=true;$("sreview").hidden=false;
  $("stext").innerHTML='Send <b>'+esc(r.amount)+'</b> to<br><code>'+esc(r.to)+'</code><br>'+
   'Fee '+esc(r.fee)+' (burned) · <b>'+esc(r.total)+'</b> leaves this wallet · '+esc(r.after)+' left'+(r.memo?'<br>Memo: <code>'+esc(r.memo)+'</code>':"")}
 catch(e){$("serr").textContent=e.message;resetSend()}};
$("sedit").onclick=resetSend;
$("sgo").onclick=async()=>{if(!sreview)return;const r=sreview;$("serr").textContent="";$("sgo").disabled=true;
 try{const e=await post("/api/send",{to:r.to,atoms:r.atoms,fee_atoms:r.fee_atoms,memo:r.memo});
  const href=txHref(e.txid);
  $("sdonetext").innerHTML='Sent '+esc(e.amount)+'. It goes into the next block'+(href?' · <a href="'+esc(href)+'" target="_blank" rel="noopener noreferrer">view it on the explorer</a>':' · transaction <code>'+esc(shortHash(e.txid))+'</code>');
  $("sdone").hidden=false;$("sto").value="";$("samt").value="";$("smemo").value=""}
 catch(e){$("serr").textContent=e.message}
 resetSend();loadAsk(false);refresh()};
refresh();setInterval(refresh,5000);loadAsk(true);setInterval(()=>{if(!quote)loadAsk(false)},60000);
</script></body></html>
"""

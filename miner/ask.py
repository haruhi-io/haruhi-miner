"""Ask page for the miner dashboard: spend the payout wallet's coins on a model.

Wraps wallet/selfpay.py in two steps, so the page can show the price before
anything is signed:

1. `quote`: read the chain tip, ask the gateway for a job (`POST /v1/jobs`),
   and run every check `check_request` makes (your prompt, model, token
   limit, the job's hash, the price within your limits). Nothing is signed.
   The gateway keeps an unpaid job for `SELF_PAY_TTL_S` (120 s); the quote
   is honoured here for a little less.
2. `pay`: sign that exact payment, run the job, and check the answer's proof
   (`verify_answer`). The coins move only if the validators accept the
   answer; otherwise the gateway releases the hold and nothing is spent.

Limits, set on the page and saved in DATA_DIR/ask.json: the most one question
may cost, and the most all questions may cost in 24 hours. Only amounts are
logged (DATA_DIR/ask_spend.jsonl, to enforce the daily limit); prompts and
answers stay in memory for the page and are gone when the miner restarts.

One question at a time: the chain holds one self-pay payment per address.

Terms: when the gateway requires its terms (`GET /v1/terms`), the page shows
the links and the version and asks you to type `I agree` before the first
price; the accepted version is kept next to the wallet (`wallet.json.terms.json`,
wallet/terms.py) and sent with every job. A new version asks again.
`ASK_ACCEPT_TERMS=VERSION` accepts it without the page.

The key: the page pays from the payout address, so it needs that address's
key. When DATA_DIR/wallet.json holds it, that is used. When it doesn't
(MINER_ADDRESS set to another wallet's address), the page offers to pick the
wallet file that does:

* browse this machine's folders from the page (`browse`): works the same on
  a headless box reached through an SSH tunnel, since the listing comes from
  the miner, not the browser; inside Docker it lists the container, so mount
  the file in first;
* or pick it with the browser's own file dialog (the browser's machine): the
  file's content is sent to the miner and kept in memory only, unless
  "remember" is ticked, which saves a copy (owner-only) in DATA_DIR;
* or, without any page, `ASK_WALLET=/path/to/wallet.json`.

A picked path is remembered in DATA_DIR/ask_wallet.json. A passphrase is
never written down: after a restart an encrypted file asks for it again,
unless HARUHI_PASSPHRASE_FILE holds it.

Sending coins: the same key also signs plain transfers from the payout
address to any other wallet, in two steps like a question. `send_check`
reads the balance, the pending spends and the chain's fee and returns what
would leave the wallet (nothing is signed). `send` signs exactly the reviewed
amount and fee with the chain's next nonce and broadcasts it (`/tx/send`).
Sends don't count against the spending limits above (those cap questions);
the review on the page is the check. Refused while a question is running:
its payment holds the address's next nonce. ASK=0 turns sending off too.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

from proto.units import ATOMS_PER_COIN, hrh

LIMITS_FILE = "ask.json"
WALLET_CHOICE_FILE = "ask_wallet.json"   # {"path": ..., "copy": bool}: the picked key file
WALLET_COPY_FILE = "ask_wallet_key.json"  # a browser-picked file, when "remember" was ticked
MAX_WALLET_BYTES = 1_000_000
MAX_LISTING = 1000
SPEND_FILE = "ask_spend.jsonl"
DEFAULT_LIMITS = {"max_per_question": 100.0, "max_per_day": 500.0}
TEMPERATURE = 0.7
QUOTE_TTL_S = 100.0          # under the gateway's 120 s, so a quote we show is still payable
MAX_PROMPT_CHARS = 8000
TOKEN_CHOICES = (100, 250, 500, 1000)
HIDDEN_MODELS = {"pouw-mock", "pouw-auto"}
HISTORY = 10
DEFAULT_FEE_ATOMS = 1000     # the chain's MIN_TX_FEE_ATOMS when /work/pending can't be read


class AskError(Exception):
    """Shown on the page as is."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def load_limits(data_dir: Path) -> dict[str, float]:
    try:
        raw = json.loads((data_dir / LIMITS_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        raw = {}
    out = dict(DEFAULT_LIMITS)
    for k in DEFAULT_LIMITS:
        try:
            if k in raw:
                out[k] = float(raw[k])
        except (TypeError, ValueError):
            pass
    return out


def validate_limits(body: Any) -> dict[str, float]:
    if not isinstance(body, dict):
        raise ValueError("expected a JSON object")
    out: dict[str, float] = {}
    for k in DEFAULT_LIMITS:
        if k in body:
            v = round(float(body[k]), 8)
            if not 0 <= v <= 1_000_000:
                raise ValueError(f"{k} must be 0..1,000,000 HRH")
            out[k] = v
    if not out:
        raise ValueError("nothing to change")
    return out


def save_limits(data_dir: Path, changes: dict[str, float]) -> dict[str, float]:
    merged = {**load_limits(data_dir), **changes}
    path = data_dir / LIMITS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, indent=2), "utf-8")
    tmp.replace(path)
    return merged


def open_payout_key(address: str, *, path: Path, passphrase: str | None = None,
                    content: dict | None = None) -> Any:
    """The Keypair for `address` from a wallet file (or its uploaded `content`).
    Raises AskError with a sentence for the page; status 401 means "needs its passphrase"."""
    from haruhi_wallet import keyfile
    from haruhi_wallet.store import WalletError, WalletStore

    name = path.name
    try:
        store = WalletStore(path, prompt=False, passphrase=passphrase or None, content=content)
    except keyfile.KeyfileError as exc:
        msg = str(exc)
        if "is encrypted" in msg:
            raise AskError(f"{name} is encrypted: type its passphrase.", 401) from None
        if "wrong passphrase" in msg:
            raise AskError(f"Wrong passphrase for {name} (or the file was changed).", 401) from None
        raise AskError(f"Can't open {name}: {msg}") from None
    except WalletError as exc:
        raise AskError(str(exc)) from None
    except FileNotFoundError:
        raise AskError(f"{path} doesn't exist (any more).", 404) from None
    except IsADirectoryError:
        raise AskError(f"{path} is a folder, not a wallet file.") from None
    except PermissionError:
        raise AskError(f"The miner isn't allowed to read {path}.", 403) from None
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise AskError(f"{name} isn't a Haruhi wallet file ({type(exc).__name__}).") from None
    for acct in store.accounts:
        if acct.address == address:
            return store.keypair(acct.label)
    if not store.accounts:
        raise AskError(f"{name} holds no keys.")
    held = ", ".join(a.address[:16] + "…" for a in store.accounts[:5])
    raise AskError(f"{name} doesn't hold the key for this miner's payout address {address}. "
                   f"It holds: {held}")


def parse_coins(value: Any) -> int:
    """An amount typed in HRH ("12.5", 12.5) as atoms. Exact: no float rounding."""
    from decimal import Decimal, InvalidOperation

    text = str(value if value is not None else "").strip().replace(",", "").replace("_", "")
    if text.upper().endswith("HRH"):
        text = text[:-3].strip()
    try:
        d = Decimal(text)
    except InvalidOperation:
        raise AskError("type the amount in HRH, like 12.5") from None
    if not d.is_finite() or d <= 0:
        raise AskError("the amount must be more than 0")
    if d > 10**15:  # before the multiply: a huge exponent would overflow it
        raise AskError("that's more than this wallet holds")
    atoms = d * ATOMS_PER_COIN
    if atoms != atoms.to_integral_value():
        raise AskError("HRH has 8 decimal places at most")
    return int(atoms)


def coins_text(atoms: int) -> str:
    """`1250000000` -> `"12.5"`: exact, for an input field."""
    return hrh(atoms)[: -len(" HRH")].replace(",", "")


def check_destination(to: str, own: str) -> str:
    """The address to send to, or AskError with a sentence for the page."""
    from haruhi_wallet.address import hrp, is_valid_address
    from haruhi_wallet.bech32 import decode_segwit_style

    to = to.strip()
    if not to:
        raise AskError("type the address to send to")
    if is_valid_address(to):
        if to == own:
            raise AskError("that's this wallet's own address")
        return to
    if is_valid_address(to.lower()):
        raise AskError("type the address in lowercase (the chain keeps each address in one spelling)")
    here = hrp()
    for other in ("haruhi", "testhrh"):
        if other != here and decode_segwit_style(other, to.lower()) is not None:
            net = "testnet" if other == "testhrh" else "mainnet"
            raise AskError(f"that's a {net} address; this miner is on the other network ({here}1…)")
    raise AskError(f"that isn't a Haruhi address (they start with {here}1 and are checksummed; "
                   "copy it rather than typing it)")


def browse(directory: str | None, data_dir: Path) -> dict[str, Any]:
    """One folder of the miner's own file system, for picking a wallet file on
    the page. The listing is the miner machine's (or container's), whatever
    machine the browser runs on."""
    raw = (directory or "").strip()
    d = Path(raw).expanduser() if raw else Path.home()
    try:
        d = d.resolve()
        if not d.is_dir():
            d = d.parent if d.parent.is_dir() else Path.home()
        with os.scandir(d) as it:
            listing = list(it)
    except PermissionError:
        raise AskError(f"The miner isn't allowed to open {d}.", 403) from None
    except OSError as exc:
        raise AskError(f"Can't open {d}: {exc.strerror or type(exc).__name__}") from None
    entries = []
    for e in listing:
        try:
            is_dir = e.is_dir()
        except OSError:
            continue
        if not is_dir and not e.name.lower().endswith(".json"):
            continue  # wallet files are JSON; anything else is noise here
        entries.append({"name": e.name, "dir": is_dir})
    entries.sort(key=lambda x: (not x["dir"], x["name"].startswith("."), x["name"].lower()))
    roots = [("Home", Path.home()), ("Miner data", data_dir)]
    if os.name == "nt":
        roots += [(f"{c}:", Path(f"{c}:\\")) for c in "CDEFGH" if Path(f"{c}:\\").exists()]
    else:
        roots.append(("/", Path("/")))
        if Path("/mnt/c").is_dir():  # WSL: the Windows drive
            roots.append(("Windows C:", Path("/mnt/c")))
    return {"dir": str(d), "parent": None if d.parent == d else str(d.parent),
            "entries": entries[:MAX_LISTING], "truncated": len(entries) > MAX_LISTING,
            "roots": [{"name": n, "dir": str(p)} for n, p in roots if p.is_dir()]}


def _save_copy(dest: Path, content: dict) -> None:
    """Keep a browser-picked wallet file in DATA_DIR, owner-only. An encrypted
    file is saved as it came, still encrypted; mainnet refuses a plaintext one."""
    from haruhi_wallet import keyfile, network, private_file

    if not keyfile.is_sealed(content) and network.current().name == "mainnet":
        raise AskError("Not remembered: mainnet keys are only kept encrypted. Encrypt the wallet file "
                       "first, or untick Remember.")
    tmp = dest.with_name(dest.name + ".tmp")
    fd = private_file.create(tmp)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(content, indent=2) + "\n")
    os.replace(tmp, dest)


class AskService:
    def __init__(self, *, gateway: str, chain_url: str, payout_address: str,
                 wallet_path: Path | None, data_dir: Path,
                 client_factory: Callable[[float], Any] | None = None,
                 clock: Callable[[], float] = time.time, accept_terms: str = "",
                 ask_wallet: str = "", route: Any = None) -> None:
        from miner.route import Route
        from wallet.terms import TermsStore, store_path_for

        self.route = route or Route([gateway], [chain_url])  # which gateway and chain to ask now
        self.address = payout_address
        self.data_dir = data_dir
        self.wallet_path: Path | None = None    # the file the key came from (None: in memory only)
        self._keypair: Any = None
        self._source = ""                       # "local" | "env" | "picked" | "upload"
        self._locked: Path | None = None        # a known file that still needs its passphrase
        self._wallet_note = ""                  # why a remembered or ASK_WALLET file didn't open
        self._client = client_factory or (lambda timeout: httpx.Client(timeout=timeout))
        self._now = clock
        self._lock = threading.Lock()
        self._busy = False                      # a paid job is running
        self._quote: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._sends: list[dict[str, Any]] = []  # this run's transfers, newest first (memory only)
        self._models: list[dict[str, Any]] = []
        self._models_at = 0.0
        self._models_from = ""                  # the gateway they came from; same for the terms
        self.accept_terms_flag = accept_terms.strip()
        self._terms_store_for = lambda p: TermsStore(store_path_for(p) if p else data_dir / "terms.json")
        self.terms_store = self._terms_store_for(None)
        self._terms: dict[str, Any] | None = None
        self._terms_at = 0.0
        self._terms_from = ""
        self._load_key(wallet_path, ask_wallet.strip())

    # ------------------------------------------------------------ the key
    def _use(self, keypair: Any, path: Path | None, source: str) -> None:
        with self._lock:
            self._keypair, self.wallet_path, self._source = keypair, path, source
            self._locked, self._wallet_note = None, ""
            self._quote = None
            self.terms_store = self._terms_store_for(path)

    def _try(self, path: Path, source: str) -> bool:
        try:
            self._use(open_payout_key(self.address, path=path), path, source)
            return True
        except AskError as exc:
            if exc.status == 401:
                self._locked = path
            self._wallet_note = f"{path}: {exc}"
            return False

    def _load_key(self, local: Path | None, env_path: str) -> None:
        """At start: the miner's own wallet, else ASK_WALLET, else the file picked on the page."""
        if local is not None and local.is_file() and self._try(local, "local"):
            return
        if env_path:
            self._try(Path(env_path).expanduser(), "env")
            return  # set by the operator: a remembered page choice doesn't override it
        choice = self._remembered()
        if choice:
            self._try(Path(choice["path"]), "upload" if choice.get("copy") else "picked")

    def _remembered(self) -> dict[str, Any] | None:
        try:
            raw = json.loads((self.data_dir / WALLET_CHOICE_FILE).read_text("utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) and isinstance(raw.get("path"), str) else None

    def _remember(self, path: Path, copy: bool) -> None:
        dest = self.data_dir / WALLET_CHOICE_FILE
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps({"path": str(path), "copy": copy}, indent=2), "utf-8")
        tmp.replace(dest)

    def choose_wallet(self, body: Any) -> dict[str, Any]:
        """Use the wallet file picked on the page: `path` on this machine, or the
        `content` of a file picked in the browser (`name`, `remember`)."""
        if not isinstance(body, dict):
            raise AskError("expected a JSON object")
        if self._source == "local":
            raise AskError("This miner already pays from its own wallet file.", 409)
        if self._source == "env":
            raise AskError("ASK_WALLET names the key file for this miner; change it there.", 409)
        if self._busy:
            raise AskError("a question is still running; wait for its answer", 409)
        passphrase = str(body.get("passphrase") or "")
        if "content" in body:
            text = str(body.get("content") or "")
            if len(text.encode()) > MAX_WALLET_BYTES:
                raise AskError("that file is too big to be a wallet file")
            name = Path(str(body.get("name") or "wallet.json")).name or "wallet.json"
            try:
                content = json.loads(text)
            except ValueError:
                raise AskError(f"{name} isn't a Haruhi wallet file (not JSON).") from None
            if not isinstance(content, dict):
                raise AskError(f"{name} isn't a Haruhi wallet file.")
            keypair = open_payout_key(self.address, path=self.data_dir / name, passphrase=passphrase,
                                      content=content)
            if body.get("remember"):
                copy = self.data_dir / WALLET_COPY_FILE
                _save_copy(copy, content)
                self._remember(copy, copy=True)
                self._use(keypair, copy, "upload")
            else:
                self._forget_files()
                self._use(keypair, None, "upload")
        else:
            raw = str(body.get("path") or "").strip()
            if not raw:
                raise AskError("pick a file first")
            path = Path(raw).expanduser()
            if not path.is_absolute():
                raise AskError("give the full path of the file")
            keypair = open_payout_key(self.address, path=path, passphrase=passphrase)
            self._forget_files(keep_choice=True)
            self._remember(path, copy=False)
            self._use(keypair, path, "picked")
        return self.wallet_status()

    def _forget_files(self, keep_choice: bool = False) -> None:
        (self.data_dir / WALLET_COPY_FILE).unlink(missing_ok=True)
        if not keep_choice:
            (self.data_dir / WALLET_CHOICE_FILE).unlink(missing_ok=True)

    def forget_wallet(self) -> dict[str, Any]:
        """Stop paying from the picked file; delete the copy this page saved, if any."""
        if self._source in ("local", "env"):
            raise AskError("This key isn't picked on the page (it's the miner's own wallet, or ASK_WALLET); "
                           "nothing to forget here.", 409)
        if self._busy:
            raise AskError("a question is still running; wait for its answer", 409)
        self._forget_files()
        with self._lock:
            self._keypair, self.wallet_path, self._source, self._locked = None, None, "", None
            self._wallet_note, self._quote = "", None
            self.terms_store = self._terms_store_for(None)
        return self.wallet_status()

    def wallet_status(self) -> dict[str, Any]:
        return {
            "source": self._source or None,
            "path": str(self.wallet_path) if self.wallet_path else None,
            "locked": str(self._locked) if self._locked else None,
            "note": self._wallet_note or None,
            "can_pick": self._source not in ("local", "env"),
            "data_dir": str(self.data_dir),
        }

    # ------------------------------------------------------------ state
    @property
    def enabled(self) -> bool:
        return self._keypair is not None

    def spent_24h_atoms(self) -> int:
        cutoff = self._now() - 86400
        total = 0
        try:
            with open(self.data_dir / SPEND_FILE, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if float(row.get("t", 0)) >= cutoff:
                        total += int(row.get("atoms", 0))
        except OSError:
            pass
        return total

    def _record_spend(self, atoms: int, job_id: str, txid: str, model: str) -> None:
        path = self.data_dir / SPEND_FILE
        cutoff = self._now() - 7 * 86400
        rows: list[str] = []
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        if float(json.loads(line).get("t", 0)) >= cutoff:
                            rows.append(line.rstrip("\n"))
                    except ValueError:
                        continue
        except OSError:
            pass
        rows.append(json.dumps({"t": self._now(), "atoms": atoms, "job_id": job_id,
                                "txid": txid, "model": model}))
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(rows) + "\n", "utf-8")
        tmp.replace(path)

    def models(self) -> list[dict[str, Any]]:
        """Models the network serves now, with a price estimate per token limit (cached 60 s)."""
        gateway = self.route.pick()[0]
        with self._lock:
            if self._models and self._models_from == gateway and self._now() - self._models_at < 60:
                return self._models
        with self._client(10.0) as c:
            r = c.get(f"{gateway}/v1/models")
            r.raise_for_status()
            body = r.json()
            try:
                offers = c.get(f"{gateway}/v1/capacity").json().get("offers", [])
            except Exception:  # noqa: BLE001 - only used to label models
                offers = None
        servers: dict[str, set[str]] = {}
        for o in offers or []:
            for m in o.get("models") or []:
                servers.setdefault(m.get("model_id"), set()).add(o.get("payout_address") or "")
        out = []
        for m in body.get("data", []):
            p = m.get("pouw") or {}
            if m.get("id") in HIDDEN_MODELS or not p.get("available"):
                continue
            # The gateway's floor per 1,000 tokens already includes the model's work weight.
            per_1k = int(p.get("min_price_atoms_per_1k_tokens") or 0)
            out.append({"id": m["id"], "description": p.get("description", ""),
                        "default": m["id"] == body.get("default_model"),
                        # A wallet can't pay itself: if only this miner serves the model, it can't be asked.
                        "self_only": offers is not None and servers.get(m["id"], set()) == {self.address},
                        "estimate": {str(n): per_1k * n / 1000 / ATOMS_PER_COIN for n in TOKEN_CHOICES}})
        with self._lock:
            self._models, self._models_at, self._models_from = out, self._now(), gateway
        return out

    # ------------------------------------------------------------ terms
    def gateway_terms(self, fresh: bool = False) -> dict[str, Any] | None:
        """The gateway's terms (cached 60 s); None if it can't be asked."""
        from wallet.terms import fetch_terms

        gateway = self.route.pick()[0]
        with self._lock:
            if not fresh and self._terms is not None and self._terms_from == gateway \
                    and self._now() - self._terms_at < 60:
                return self._terms
        with self._client(10.0) as c:
            t = fetch_terms(gateway, c)
        with self._lock:
            self._terms, self._terms_at, self._terms_from = t, self._now(), gateway
        return t

    def _accepted_version(self, terms: dict[str, Any] | None) -> str:
        """The version to send, or raise AskError(428) if the terms still need accepting."""
        from wallet.terms import TermsNotAccepted, resolve

        try:
            return resolve(terms, self.terms_store, self.accept_terms_flag, None)
        except TermsNotAccepted:
            raise AskError("This gateway asks you to accept its terms first (shown above). "
                           "Nothing was paid.", 428) from None

    def terms_status(self) -> dict[str, Any]:
        try:
            t = self.gateway_terms()
        except Exception:  # noqa: BLE001 - shown on the page
            t = None
        if not t or not t.get("required"):
            return {"required": False}
        try:
            self._accepted_version(t)
            accepted = True
        except AskError:
            accepted = False
        return {**t, "accepted": accepted}

    def accept_terms(self, body: Any) -> dict[str, Any]:
        """The person typed `I agree` for this version on the page."""
        from wallet.terms import AGREE, agreed

        if not isinstance(body, dict):
            raise AskError("expected a JSON object")
        if not agreed(str(body.get("text") or "")):
            raise AskError(f"type '{AGREE}' to accept the terms; nothing was accepted")
        t = self.gateway_terms(fresh=True)
        if not t or not t.get("required"):
            raise AskError("this gateway doesn't ask for terms right now", 409)
        if str(body.get("version") or "") != str(t.get("version")):
            raise AskError(f"the gateway's terms are now version {t.get('version')}; read them again", 409)
        self.terms_store.accept(str(t.get("terms_url") or ""), str(t["version"]))
        return self.terms_status()

    def status(self) -> dict[str, Any]:
        limits = load_limits(self.data_dir)
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "why_disabled": None if self.enabled else
            "This miner pays out to an address whose key isn't on this machine (MINER_ADDRESS), so it can't pay from it.",
            "wallet": self.wallet_status(),
            "limits": limits,
            "spent_24h": self.spent_24h_atoms() / ATOMS_PER_COIN,
            "token_choices": list(TOKEN_CHOICES),
            "busy": self._busy,
            "history": list(self._history),
            "sends": list(self._sends),
        }
        try:
            out["models"] = self.models()
        except Exception as exc:  # noqa: BLE001 - shown on the page
            out["models"], out["models_error"] = [], f"can't list models: {type(exc).__name__}"
        out["terms"] = self.terms_status()
        return out

    def _balance_atoms(self) -> int | None:
        """This wallet's balance on chain; None if the chain can't be read."""
        try:
            chain = self.route.pick()[1]
            with self._client(10.0) as c:
                r = c.get(f"{chain}/wallet/balance/{self.address}")
                r.raise_for_status()
                return int(r.json().get("atoms") or 0)
        except Exception:  # noqa: BLE001 - only adds a line to a message
            return None

    def _money_note(self, over_limit: bool) -> str:
        """What the wallet holds and, when a limit refused the price, what the limits allow."""
        bal = self._balance_atoms()
        held = f"Your wallet holds {hrh(bal)}." if bal is not None else ""
        if not over_limit:
            return held
        limits = load_limits(self.data_dir)
        per_q = int(limits["max_per_question"] * ATOMS_PER_COIN)
        left = max(0, int(limits["max_per_day"] * ATOMS_PER_COIN) - self.spent_24h_atoms())
        return (f"{held} Your limits: {hrh(per_q)} per question, {hrh(left)} left for today. "
                "Raise them under Spending limits, or pick a shorter answer or a smaller model.").strip()

    def _cap_atoms(self) -> int:
        limits = load_limits(self.data_dir)
        left = int(limits["max_per_day"] * ATOMS_PER_COIN) - self.spent_24h_atoms()
        return max(0, min(int(limits["max_per_question"] * ATOMS_PER_COIN), left))

    # ------------------------------------------------------------ step 1
    def quote(self, body: Any) -> dict[str, Any]:
        from wallet.selfpay import GatewayError, SelfPayRefused, chain_tip, check_request, prepare

        if not self.enabled:
            raise AskError("pick the wallet file that holds the payout key first", 409)
        if not isinstance(body, dict):
            raise AskError("expected a JSON object")
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise AskError("type a question first")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise AskError(f"the question is too long ({len(prompt)} characters; the limit is {MAX_PROMPT_CHARS})")
        try:
            max_tokens = int(body.get("max_tokens") or 250)
        except (TypeError, ValueError):
            raise AskError("bad answer length") from None
        if max_tokens not in TOKEN_CHOICES:
            raise AskError(f"answer length must be one of {list(TOKEN_CHOICES)} tokens")
        model = str(body.get("model") or "")
        gateway, chain = self.route.pick(fresh=True)  # this quote stays with them, payment included
        live = {m["id"]: m for m in self.models()}
        if model not in live:
            raise AskError(f"{model or 'that model'} isn't being served right now")
        if live[model].get("self_only"):
            raise AskError(SELF_ONLY)
        if self._busy:
            raise AskError("a question is still running; wait for its answer", 409)
        cap = self._cap_atoms()
        if cap <= 0:
            raise AskError("your spending limit is used up (raise it below, or wait for the 24 hours to roll over)")

        accept = self._accepted_version(self.gateway_terms())
        messages = [{"role": "user", "content": prompt}]
        job_id = uuid.uuid4().hex
        try:
            with self._client(30.0) as c:
                tip = chain_tip([chain], c)
                if tip is None:
                    raise AskError(f"can't read the chain tip from {chain}", 502)
                prepared = prepare(gateway, address=self.address, messages=messages, model=model,
                                   max_tokens=max_tokens, temperature=TEMPERATURE, max_atoms=cap,
                                   client=c, job_id=job_id, seed_height=tip, accept_terms=accept)
            if prepared.get("bootstrap") and prepared.get("payment") is None:
                # Before the chain asks for payments: a free job, nothing to sign.
                pay = {"atoms": 0, "fee_atoms": 0, "bootstrap": True}
            else:
                pay = check_request(prepared, address=self.address, messages=messages, model=model,
                                    max_tokens=max_tokens, temperature=TEMPERATURE, max_atoms=cap,
                                    job_id=job_id, tip_height=tip)
        except GatewayError as exc:
            from wallet.terms import terms_from_error

            if terms_from_error(exc) is not None:  # new version since we last looked
                with self._lock:
                    self._terms = None
                raise AskError("This gateway's terms changed; accept the new version (shown above) "
                               "to continue. Nothing was paid.", 428) from None
            msg = _gateway_message(exc, paying=False)
            if exc.status == 402:
                body = exc.body if isinstance(exc.body, dict) else {}
                detail = body.get("detail") if isinstance(body.get("detail"), dict) else {}
                msg += " " + self._money_note(over_limit=detail.get("error") != "insufficient_funds")
            raise AskError(msg, 402 if exc.status == 402 else 502) from None
        except SelfPayRefused as exc:
            raise AskError(f"{exc}. {self._money_note(over_limit=True)}", 409) from None
        except httpx.HTTPError as exc:
            raise AskError(f"gateway unreachable: {type(exc).__name__}", 502) from None
        total = int(pay["atoms"]) + int(pay["fee_atoms"])
        quote = {
            "job_id": prepared["job_id"], "model": prepared["job"]["model_id"],
            "miner_id": prepared.get("miner_id", ""), "max_tokens": max_tokens,
            "total": total / ATOMS_PER_COIN, "to_miner": int(pay["atoms"]) / ATOMS_PER_COIN,
            "burned": int(pay["fee_atoms"]) / ATOMS_PER_COIN, "expires_in": QUOTE_TTL_S,
        }
        with self._lock:
            self._quote = {**quote, "_prepared": prepared, "_pay": pay, "_messages": messages,
                           "_prompt": prompt, "_gateway": gateway, "_chain": chain,
                           "_expires_at": self._now() + QUOTE_TTL_S}
        return quote

    def cancel(self) -> None:
        with self._lock:
            self._quote = None

    # ------------------------------------------------------------ step 2
    def pay(self, body: Any) -> dict[str, Any]:
        from wallet.selfpay import GatewayError, run, sign_request, verify_answer

        job_id = str((body or {}).get("job_id") or "") if isinstance(body, dict) else ""
        with self._lock:
            q = self._quote
            if q is None or q["job_id"] != job_id:
                raise AskError("that price is no longer on offer; get a new one", 409)
            if self._now() > q["_expires_at"]:
                self._quote = None
                raise AskError("the price expired (the gateway holds it for 2 minutes); get a new one", 409)
            if self._busy:
                raise AskError("a question is still running; wait for its answer", 409)
            total_atoms = int(q["_pay"]["atoms"]) + int(q["_pay"]["fee_atoms"])
            if total_atoms > self._cap_atoms():
                self._quote = None
                raise AskError("this would go over your spending limit; get a new price", 409)
            if self._keypair is None:
                self._quote = None
                raise AskError("pick the wallet file that holds the payout key first", 409)
            self._quote, self._busy, keypair = None, True, self._keypair
        started = self._now()
        try:
            tx = None if q["_pay"].get("bootstrap") else sign_request(q["_pay"], keypair)
            try:
                with self._client(300.0) as c:
                    out = run(q["_gateway"], job_id, tx, client=c)
                    problems = verify_answer(out, q["_prepared"]["job_commitment"], q["_chain"], c,
                                             seed_height=q["_prepared"]["job"].get("seed_height"))
            except GatewayError as exc:
                raise AskError(_gateway_message(exc, paying=True), 502) from None
            except httpx.HTTPError as exc:
                raise AskError(f"lost the gateway while waiting ({type(exc).__name__}). If the answer "
                               "passed, the payment still lands; check your balance.", 502) from None
            p = out.get("pouw") or {}
            charged = int(p.get("charged_atoms") or total_atoms)
            txid = str(p.get("payment_txid") or getattr(tx, "txid", "") or "")
            self._record_spend(charged, job_id, txid, q["model"])
            answer = out["choices"][0]["message"]["content"]
            entry = {
                "t": started, "prompt": q["_prompt"], "answer": answer, "model": q["model"],
                "miner_id": p.get("miner_id") or q["miner_id"], "paid": charged / ATOMS_PER_COIN,
                "txid": txid, "seconds": round(self._now() - started, 1),
                "verified": not problems, "problems": problems,
                "tokens": (out.get("usage") or {}).get("completion_tokens"),
                "max_tokens": q["max_tokens"],
            }
            entry["cut_off"] = entry["tokens"] is not None and entry["tokens"] >= q["max_tokens"]
            with self._lock:
                self._history = ([entry] + self._history)[:HISTORY]
            return entry
        finally:
            with self._lock:
                self._busy = False


    # ------------------------------------------------------------ sending coins
    def _spendable(self, client: Any, chain: str) -> dict[str, int]:
        """Balance, what pending spends already claim, the next nonce and the fee, from the chain."""
        try:
            bal = client.get(f"{chain}/wallet/balance/{self.address}")
            bal.raise_for_status()
            n = client.get(f"{chain}/wallet/nonce/{self.address}")
            n.raise_for_status()
            nonce = n.json()
            balance = int(bal.json().get("atoms") or 0)
            pending = int(nonce.get("pending_spend_atoms") or 0)
            next_nonce = int(nonce["next_nonce"])
        except Exception as exc:  # noqa: BLE001 - no balance, no send
            raise AskError(f"can't read this wallet's balance from the chain ({type(exc).__name__}); "
                           "try again in a moment", 502) from None
        try:
            w = client.get(f"{chain}/work/pending")
            w.raise_for_status()
            fee = int(w.json().get("min_tx_fee_atoms") or DEFAULT_FEE_ATOMS)
        except Exception:  # noqa: BLE001 - the chain's default; it refuses a fee too low anyway
            fee = DEFAULT_FEE_ATOMS
        return {"balance": balance, "pending": pending, "nonce": next_nonce, "fee": fee,
                "available": max(0, balance - pending)}

    def _send_fields(self, body: Any) -> tuple[str, str]:
        from haruhi_wallet.tx import _check_memo

        if not isinstance(body, dict):
            raise AskError("expected a JSON object")
        to = check_destination(str(body.get("to") or ""), self.address)
        memo = str(body.get("memo") or "").strip()
        bad = _check_memo(memo)
        if bad:
            raise AskError(bad)
        return to, memo

    def send_check(self, body: Any) -> dict[str, Any]:
        """What sending `coins` (or `all`) to `to` would move. Nothing is signed.
        With `all` and no `to`, only works out the most that can be sent."""
        if self._keypair is None:
            raise AskError("pick the wallet file that holds the payout key first", 409)
        if not isinstance(body, dict):
            raise AskError("expected a JSON object")
        send_all = bool(body.get("all"))
        if send_all and not str(body.get("to") or "").strip():
            to, memo = "", ""
        else:
            to, memo = self._send_fields(body)
        with self._client(15.0) as c:
            s = self._spendable(c, self.route.pick()[1])
        if send_all:
            atoms = s["available"] - s["fee"]
            if atoms <= 0:
                raise AskError(f"nothing to send: this wallet has {hrh(s['available'])} free, "
                               f"and a transfer burns a {hrh(s['fee'])} fee")
        else:
            atoms = parse_coins(body.get("coins"))
        total = atoms + s["fee"]
        if total > s["available"]:
            held = f" ({hrh(s['pending'])} of it is already on its way out)" if s["pending"] else ""
            raise AskError(f"not enough coins: {hrh(atoms)} plus the {hrh(s['fee'])} fee is {hrh(total)}, "
                           f"and this wallet has {hrh(s['available'])} free{held}", 409)
        return {
            "to": to, "memo": memo, "atoms": atoms, "fee_atoms": s["fee"], "total_atoms": total,
            "coins": coins_text(atoms), "amount": hrh(atoms), "fee": hrh(s["fee"]), "total": hrh(total),
            "available": hrh(s["available"]), "after": hrh(s["available"] - total),
        }

    def send(self, body: Any) -> dict[str, Any]:
        """Sign and broadcast the reviewed transfer: exactly `atoms` and `fee_atoms` to `to`."""
        from haruhi_wallet.tx import build_signed_transfer

        to, memo = self._send_fields(body)
        try:
            atoms, fee = int(body.get("atoms")), int(body.get("fee_atoms"))
        except (TypeError, ValueError):
            raise AskError("review the transfer first") from None
        if atoms <= 0 or fee < 0:
            raise AskError("review the transfer first")
        with self._lock:
            if self._keypair is None:
                raise AskError("pick the wallet file that holds the payout key first", 409)
            if self._busy:
                raise AskError("a question is running and its payment holds this wallet's next "
                               "transaction; send once its answer is in", 409)
            # An open price was signed for by the gateway with the nonce this send takes.
            self._quote, self._busy, keypair = None, True, self._keypair
        try:
            chain = self.route.pick(fresh=True)[1]  # one node for the nonce and the send
            with self._client(15.0) as c:
                s = self._spendable(c, chain)
                if fee < s["fee"]:
                    raise AskError(f"the chain's fee is now {hrh(s['fee'])}; review the transfer again", 409)
                if atoms + fee > s["available"]:
                    raise AskError(f"not enough coins any more: this wallet has {hrh(s['available'])} free; "
                                   "review the transfer again", 409)
                tx = build_signed_transfer(keypair=keypair, from_address=self.address, to_address=to,
                                           atoms=atoms, nonce=s["nonce"], fee_atoms=fee, memo=memo)
                try:
                    r = c.post(f"{chain}/tx/send", json=tx.model_dump())
                except httpx.HTTPError as exc:
                    raise AskError(f"lost the chain while sending ({type(exc).__name__}). It may still "
                                   f"have arrived: look for transaction {tx.txid[:16]}… on the explorer "
                                   "before sending again.", 502) from None
                if r.status_code >= 400:
                    try:
                        detail = r.json()
                        detail = detail.get("detail", detail) if isinstance(detail, dict) else detail
                    except ValueError:
                        detail = getattr(r, "text", "") or r.status_code
                    raise AskError(f"the chain refused the transfer: {detail}", 502 if r.status_code >= 500 else 409)
            entry = {"t": self._now(), "to": to, "atoms": atoms, "fee_atoms": fee, "amount": hrh(atoms),
                     "fee": hrh(fee), "memo": memo, "txid": tx.txid}
            with self._lock:
                self._sends = ([entry] + self._sends)[:HISTORY]
            return entry
        finally:
            with self._lock:
                self._busy = False


SELF_ONLY = ("Only your own miner serves this model right now, and a wallet can't pay itself. "
             "Pick another model.")
NOT_CHARGED = " You weren't charged."


def _gateway_message(exc: Exception, paying: bool) -> str:
    """The gateway's refusal as a sentence for the page. `paying`: it came after
    the payment was signed (a failed job is never charged: the hold is released)."""
    body = getattr(exc, "body", None)
    detail = body.get("detail", body) if isinstance(body, dict) else body
    code = ""
    if isinstance(detail, dict):
        code = str(detail.get("error") or "")
        detail = detail.get("message") or code or detail
    msg = str(detail or "").strip()
    for tail in ("; refunded, retry shortly", "; refunded", "; nothing was spent"):
        if msg.endswith(tail):
            msg = msg[: -len(tail)]
    status = getattr(exc, "status", 0)
    after = NOT_CHARGED if paying else ""
    if "your own address" in msg or "to yourself" in msg:
        return SELF_ONLY
    if status == 422 and paying:
        return ("The validators rejected the answer, so you weren't charged. This can happen to a correct "
                "answer too; try again, or rephrase the question.")
    if code == "payer_busy" or "already" in msg and "running" in msg:
        return "Your wallet already has a question running. Wait for its answer, then ask again." + after
    if status == 503 or code in ("miner_busy", "validators_unavailable", "busy"):
        return f"The network is busy right now ({msg}). Try again in a minute." + after
    if status == 402:
        return f"The payment couldn't go through: {msg}." + after
    if status == 404 and code == "unknown_job":
        return "The gateway no longer holds that price (it keeps one for 2 minutes). Get a new price." + after
    return f"The gateway refused ({status}): {msg}." + after


def from_env(*, gateway: str, chain_url: str, payout_address: str, wallet_path: Path | None,
             data_dir: Path, route: Any = None) -> AskService | None:
    if os.getenv("ASK", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    return AskService(gateway=gateway, chain_url=chain_url, payout_address=payout_address,
                      wallet_path=wallet_path, data_dir=data_dir,
                      accept_terms=os.getenv("ASK_ACCEPT_TERMS", ""),
                      ask_wallet=os.getenv("ASK_WALLET", ""), route=route)

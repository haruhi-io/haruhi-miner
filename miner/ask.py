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
SPEND_FILE = "ask_spend.jsonl"
DEFAULT_LIMITS = {"max_per_question": 100.0, "max_per_day": 500.0}
TEMPERATURE = 0.7
QUOTE_TTL_S = 100.0          # under the gateway's 120 s, so a quote we show is still payable
MAX_PROMPT_CHARS = 8000
TOKEN_CHOICES = (100, 250, 500, 1000)
HIDDEN_MODELS = {"pouw-mock", "pouw-auto"}
HISTORY = 10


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


class AskService:
    def __init__(self, *, gateway: str, chain_url: str, payout_address: str,
                 wallet_path: Path | None, data_dir: Path,
                 client_factory: Callable[[float], Any] | None = None,
                 clock: Callable[[], float] = time.time, accept_terms: str = "") -> None:
        from wallet.terms import TermsStore, store_path_for

        self.gateway = gateway.rstrip("/")
        self.chain_url = chain_url.rstrip("/")
        self.address = payout_address
        self.wallet_path = wallet_path
        self.data_dir = data_dir
        self._client = client_factory or (lambda timeout: httpx.Client(timeout=timeout))
        self._now = clock
        self._lock = threading.Lock()
        self._busy = False                      # a paid job is running
        self._quote: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._models: list[dict[str, Any]] = []
        self._models_at = 0.0
        self.accept_terms_flag = accept_terms.strip()
        self.terms_store = TermsStore(store_path_for(wallet_path) if wallet_path else data_dir / "terms.json")
        self._terms: dict[str, Any] | None = None
        self._terms_at = 0.0

    # ------------------------------------------------------------ state
    @property
    def enabled(self) -> bool:
        return self.wallet_path is not None and self.wallet_path.is_file()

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
        with self._lock:
            if self._models and self._now() - self._models_at < 60:
                return self._models
        with self._client(10.0) as c:
            r = c.get(f"{self.gateway}/v1/models")
            r.raise_for_status()
            body = r.json()
            try:
                offers = c.get(f"{self.gateway}/v1/capacity").json().get("offers", [])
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
            self._models, self._models_at = out, self._now()
        return out

    # ------------------------------------------------------------ terms
    def gateway_terms(self, fresh: bool = False) -> dict[str, Any] | None:
        """The gateway's terms (cached 60 s); None if it can't be asked."""
        from wallet.terms import fetch_terms

        with self._lock:
            if not fresh and self._terms is not None and self._now() - self._terms_at < 60:
                return self._terms
        with self._client(10.0) as c:
            t = fetch_terms(self.gateway, c)
        with self._lock:
            self._terms, self._terms_at = t, self._now()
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
            "limits": limits,
            "spent_24h": self.spent_24h_atoms() / ATOMS_PER_COIN,
            "token_choices": list(TOKEN_CHOICES),
            "busy": self._busy,
            "history": list(self._history),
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
            with self._client(10.0) as c:
                r = c.get(f"{self.chain_url}/wallet/balance/{self.address}")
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
            raise AskError("this miner has no local payout wallet to pay from", 409)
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
                tip = chain_tip([self.chain_url], c)
                if tip is None:
                    raise AskError(f"can't read the chain tip from {self.chain_url}", 502)
                prepared = prepare(self.gateway, address=self.address, messages=messages, model=model,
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
                           "_prompt": prompt, "_expires_at": self._now() + QUOTE_TTL_S}
        return quote

    def cancel(self) -> None:
        with self._lock:
            self._quote = None

    # ------------------------------------------------------------ step 2
    def pay(self, body: Any) -> dict[str, Any]:
        from wallet.selfpay import GatewayError, run, sign_request, verify_answer
        from wallet.store import WalletStore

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
            self._quote, self._busy = None, True
        started = self._now()
        try:
            store = WalletStore(self.wallet_path)
            acct = store.get(address=self.address)
            tx = None if q["_pay"].get("bootstrap") else sign_request(q["_pay"], store.keypair(acct.label))
            try:
                with self._client(300.0) as c:
                    out = run(self.gateway, job_id, tx, client=c)
                    problems = verify_answer(out, q["_prepared"]["job_commitment"], self.chain_url, c,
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
             data_dir: Path) -> AskService | None:
    if os.getenv("ASK", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    return AskService(gateway=gateway, chain_url=chain_url, payout_address=payout_address,
                      wallet_path=wallet_path, data_dir=data_dir,
                      accept_terms=os.getenv("ASK_ACCEPT_TERMS", ""))

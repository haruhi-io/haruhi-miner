"""A local OpenAI-compatible endpoint that pays for each request from your own wallet.

    python -m wallet proxy --max-coins 0.01

Point any OpenAI client at it (base URL http://127.0.0.1:8402/v1, API key =
the token it prints). Each chat completion becomes one self-paid job: the
proxy asks the gateway for the job and its price, checks the payment request
(wallet/selfpay.py `check_request`), signs it with your key, and returns the
gateway's answer with its proof checked. Your key never leaves this machine
and nobody holds coins for you; there is no account anywhere.

Safety:
* `--max-coins` caps each request; the wallet refuses to sign above it.
  `--budget-coins` caps the total for this run.
* Requests need the token (`Authorization: Bearer <token>`), kept in
  `<wallet>.proxy-token` (mode 0600). Requests from web pages (any `Origin`
  header) are refused, so a site you visit can't spend your coins.
* It listens on 127.0.0.1 unless you pass `--host`.
* The chain runs one job per paying address at a time, so requests are
  answered one after another.
* A gateway that requires its terms gets them only if you accepted them,
  with `--accept-terms VERSION` or earlier with `wallet pay` (kept in
  `<wallet>.terms.json`). The proxy never accepts on your behalf.

Not supported: streaming token by token (with `stream: true` the whole answer
arrives as one chunk), tools/function calls, images, `n` > 1.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import httpx

from haruhi_wallet import private_file
from haruhi_wallet.keys import Keypair
from wallet.selfpay import AUTO_MODELS, GatewayError, SelfPayRefused, pay_and_run
from wallet.terms import terms_from_error

ATOMS_PER_COIN = 100_000_000
DEFAULT_PORT = 8402
DEFAULT_MAX_TOKENS = 256
ROLES = {"system", "user", "assistant"}
MAX_BODY = 1 << 20  # 1 MiB of JSON is plenty for a chat request


class BadRequest(ValueError):
    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error",
                 code: str | None = None) -> None:
        super().__init__(message)
        self.status, self.kind, self.code = status, kind, code


@dataclass
class ProxyConfig:
    gateways: list[str]
    chain_url: str | None  # None: check proofs without asking a chain node (tests only)
    keypair: Keypair
    address: str
    token: str
    max_atoms: int
    budget_atoms: int | None = None
    model: str | None = None  # used when a request names a model the network doesn't serve
    max_tokens_cap: int = 1024
    seal: bool = False
    pick_miner: bool = False
    save_dir: Path | None = None
    accept_terms: str = ""  # the gateway's terms version accepted (--accept-terms or stored)
    log: Callable[[str], None] = field(default=lambda m: print(m, file=sys.stderr, flush=True))


def load_token(path: Path) -> str:
    """The proxy's bearer token, made on first use and kept with mode 0600."""
    if path.exists():
        tok = path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = "hrh-local-" + secrets.token_urlsafe(24)
    fd = private_file.create(path)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(tok + "\n")
    return tok


def _text(content: Any) -> str:
    """OpenAI message content: a string, or a list of parts of which only text is supported."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                raise BadRequest("only text message parts are supported (no images or audio)")
            out.append(str(part.get("text", "")))
        return "".join(out)
    if content is None:
        return ""
    raise BadRequest("message content must be a string or a list of text parts")


def messages_from(body: dict[str, Any]) -> list[dict[str, str]]:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("messages must be a non-empty list")
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            raise BadRequest("each message must be an object")
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role not in ROLES:
            raise BadRequest(f"message role {m.get('role')!r} is not supported (system, user, assistant)")
        out.append({"role": role, "content": _text(m.get("content"))})
    return out


class Proxy:
    """What the HTTP handler calls; kept apart from HTTP so it can be tested directly."""

    def __init__(self, cfg: ProxyConfig, client: httpx.Client | None = None) -> None:
        self.cfg = cfg
        self.client = client or httpx.Client(timeout=300.0)
        self.spent_atoms = 0
        self._job_lock = threading.Lock()  # one job per paying address at a time
        self._models: tuple[float, dict[str, Any]] | None = None

    # -- models -------------------------------------------------------------

    def models(self) -> dict[str, Any]:
        if self._models and time.monotonic() - self._models[0] < 60:
            return self._models[1]
        last: Exception | None = None
        for gw in self.cfg.gateways:
            try:
                r = self.client.get(f"{gw}/v1/models")
                if r.status_code == 200:
                    self._models = (time.monotonic(), r.json())
                    return self._models[1]
                last = GatewayError(r.status_code, r.text)
            except httpx.HTTPError as exc:
                last = exc
        raise BadRequest(f"no gateway answered /v1/models: {last}", status=502, kind="api_error")

    def pick_model(self, asked: Any) -> str | None:
        """The request's model if the network has it, else the proxy's --model (or auto)."""
        if isinstance(asked, str) and asked and asked not in AUTO_MODELS:
            try:
                known = {m.get("id") for m in self.models().get("data", [])}
            except BadRequest:
                known = {asked}  # can't check now; let the gateway decide
            if asked in known:
                return asked
        return self.cfg.model or "pouw-auto"

    # -- chat ---------------------------------------------------------------

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        if body.get("tools") or body.get("functions"):
            raise BadRequest("tools and function calls are not supported by this network")
        if int(body.get("n") or 1) != 1:
            raise BadRequest("n must be 1")
        messages = messages_from(body)
        asked = body.get("max_completion_tokens") or body.get("max_tokens") or DEFAULT_MAX_TOKENS
        try:
            max_tokens = max(1, min(int(asked), self.cfg.max_tokens_cap))
        except (TypeError, ValueError):
            raise BadRequest("max_tokens must be a number") from None
        temp = body.get("temperature")
        temperature = 0.7 if temp is None else float(temp)
        model = self.pick_model(body.get("model"))

        with self._job_lock:
            limit = self.cfg.max_atoms
            if self.cfg.budget_atoms is not None:
                left = self.cfg.budget_atoms - self.spent_atoms
                if left <= 0:
                    raise BadRequest("this proxy's --budget-coins is spent; restart it with a new budget",
                                     status=402, kind="insufficient_quota", code="insufficient_quota")
                limit = min(limit, left)
            try:
                out = pay_and_run(
                    self.cfg.gateways, keypair=self.cfg.keypair, address=self.cfg.address,
                    messages=messages, max_atoms=limit, model=model, max_tokens=max_tokens,
                    temperature=temperature, client=self.client, chain_url=self.cfg.chain_url,
                    seal=self.cfg.seal, pick_miner=True if self.cfg.pick_miner else None,
                    accept_terms=self.cfg.accept_terms,
                )
            except SelfPayRefused as exc:
                raise BadRequest(str(exc), status=402, kind="payment_refused", code="payment_refused") from exc
            except GatewayError as exc:
                if (terms := terms_from_error(exc)) is not None:
                    raise BadRequest(
                        f"the gateway requires its terms, version {terms['version']}, and this proxy hasn't "
                        f"accepted them. Read {terms.get('terms_url')}, {terms.get('privacy_url')} and "
                        f"{terms.get('risk_url')}, then restart the proxy with --accept-terms {terms['version']}. "
                        "Nothing was paid.", status=428, kind="invalid_request_error",
                        code="terms_not_accepted") from exc
                raise BadRequest(str(exc), status=exc.status if exc.status >= 400 else 502,
                                 kind="api_error" if exc.status >= 500 else "invalid_request_error") from exc
            except httpx.HTTPError as exc:
                raise BadRequest(f"couldn't reach the gateway: {exc}", status=502, kind="api_error") from exc
            pouw = out.get("pouw") or {}
            self.spent_atoms += int(pouw.get("charged_atoms") or 0)

        self._after(out)
        return out

    def _after(self, out: dict[str, Any]) -> None:
        pouw = out.get("pouw") or {}
        ver = pouw.get("verified") or {}
        charged = int(pouw.get("charged_atoms") or 0)
        self.cfg.log(f"[proxy] {out.get('model', '?')}: paid {charged / ATOMS_PER_COIN:.8f} HRH "
                     f"(total {self.spent_atoms / ATOMS_PER_COIN:.8f}), payment {pouw.get('payment_txid') or '-'}, "
                     f"{'verified' if ver.get('ok') else 'NOT verified: ' + '; '.join(ver.get('problems') or [])}")
        if self.cfg.save_dir and pouw.get("record"):
            self.cfg.save_dir.mkdir(parents=True, exist_ok=True)
            name = f"{pouw.get('job_id') or uuid.uuid4().hex}.json"
            (self.cfg.save_dir / name).write_text(json.dumps(pouw["record"], indent=2), encoding="utf-8")


def stream_chunks(out: dict[str, Any], include_usage: bool) -> list[dict[str, Any]]:
    """The answer as OpenAI `chat.completion.chunk` events (the whole text in one chunk)."""
    base = {"id": out.get("id") or f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk",
            "created": out.get("created") or int(time.time()), "model": out.get("model", "")}
    choice = (out.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": msg.get("content", "")},
                              "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}],
         "pouw": out.get("pouw")},
    ]
    if include_usage:
        chunks.append({**base, "choices": [], "usage": out.get("usage")})
    return chunks


def make_handler(proxy: Proxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "haruhi-wallet-proxy"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # the proxy logs payments itself
            pass

        def _send(self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _error(self, exc: BadRequest) -> None:
            self._send(exc.status, {"error": {"message": str(exc), "type": exc.kind, "param": None,
                                              "code": exc.code}})

        def _guard(self) -> bool:
            if self.headers.get("Origin"):
                self._error(BadRequest("requests from web pages are refused: this endpoint spends your coins",
                                       status=403, kind="permission_error"))
                return False
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not hmac.compare_digest(given.encode(), proxy.cfg.token.encode()):
                self._error(BadRequest("missing or wrong API key: use the token `python -m wallet proxy` printed",
                                       status=401, kind="authentication_error", code="invalid_api_key"))
                return False
            return True

        def do_OPTIONS(self) -> None:  # no CORS: browsers never get through
            self._send(403, {"error": {"message": "not available to web pages", "type": "permission_error"}})

        def do_GET(self) -> None:
            path = self.path.split("?")[0].rstrip("/")
            if path in ("", "/health"):
                self._send(200, {"status": "ok", "address": proxy.cfg.address,
                                 "spent_atoms": proxy.spent_atoms, "gateways": proxy.cfg.gateways})
                return
            if not self._guard():
                return
            if path == "/v1/models":
                try:
                    self._send(200, proxy.models())
                except BadRequest as exc:
                    self._error(exc)
                return
            self._error(BadRequest(f"no route {path}", status=404))

        def do_POST(self) -> None:
            path = self.path.split("?")[0].rstrip("/")
            if not self._guard():
                return
            if path != "/v1/chat/completions":
                self._error(BadRequest(f"no route {path}; only /v1/chat/completions takes POST", status=404))
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > MAX_BODY:
                    raise BadRequest("the request needs a JSON body under 1 MiB")
                try:
                    body = json.loads(self.rfile.read(n))
                except ValueError:
                    raise BadRequest("the body is not JSON") from None
                if not isinstance(body, dict):
                    raise BadRequest("the body must be a JSON object")
                out = proxy.chat(body)
            except BadRequest as exc:
                self._error(exc)
                return
            except Exception as exc:  # noqa: BLE001 - answer the client instead of dropping the socket
                self._error(BadRequest(f"proxy error: {exc}", status=500, kind="api_error"))
                return
            verified = "yes" if ((out.get("pouw") or {}).get("verified") or {}).get("ok") else "no"
            if not body.get("stream"):
                self._send(200, out, {"X-Haruhi-Verified": verified})
                return
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            payload = b"".join(f"data: {json.dumps(c)}\n\n".encode()
                               for c in stream_chunks(out, include_usage)) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Haruhi-Verified", verified)
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def serve(proxy: Proxy, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(proxy))

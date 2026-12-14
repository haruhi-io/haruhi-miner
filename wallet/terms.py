"""Accepting a gateway's terms before paying for a job (clickwrap).

A gateway that sets a terms version answers `GET /v1/terms` with
`{"required": true, "version", "terms_url", "privacy_url", "risk_url"}` and
refuses `POST /v1/jobs` with 428 `terms_not_accepted` unless the request
carries `accept_terms` equal to that version (gateway/terms.py).

The wallet shows the three links and the version, and asks the person to
type `I agree`; anything else stops before any payment. The accepted version
is kept in `<wallet>.terms.json`, keyed by the terms URL, so later jobs send
it without asking, and a new version asks again. Scripts pass
`--accept-terms VERSION` instead of typing.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import httpx

AGREE = "I agree"
TERMS_NOT_ACCEPTED = "terms_not_accepted"


class TermsNotAccepted(RuntimeError):
    """The gateway needs its terms accepted and they weren't; nothing was paid."""


def store_path_for(wallet_path: str | Path) -> Path:
    p = Path(wallet_path)
    return p.with_name(p.name + ".terms.json")


class TermsStore:
    """Accepted versions, by terms URL: {url: {"version", "accepted_at"}}."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None

    def _read(self) -> dict[str, Any]:
        if not self.path:
            return {}
        try:
            data = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def accepted(self, terms_url: str) -> str:
        row = self._read().get(terms_url)
        return str(row.get("version") or "") if isinstance(row, dict) else ""

    def accept(self, terms_url: str, version: str) -> None:
        if not self.path:
            return
        data = self._read()
        data[terms_url] = {"version": version, "accepted_at": int(time.time())}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), "utf-8")
        os.replace(tmp, self.path)


def fetch_terms(gateway: str, client: httpx.Client) -> dict[str, Any] | None:
    """The gateway's terms, {"required": False} if it has none (or predates
    them), None if it can't be asked right now."""
    try:
        r = client.get(f"{gateway.rstrip('/')}/v1/terms")
    except httpx.HTTPError:
        return None
    if r.status_code == 404:
        return {"required": False}
    if r.status_code != 200:
        return None
    try:
        body = r.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def terms_from_error(exc: Exception) -> dict[str, Any] | None:
    """The terms named in a 428 `terms_not_accepted` refusal (a GatewayError), else None."""
    if getattr(exc, "status", 0) != 428:
        return None
    body = getattr(exc, "body", None)
    detail = body.get("detail", body) if isinstance(body, dict) else None
    if isinstance(detail, dict) and detail.get("error") == TERMS_NOT_ACCEPTED and detail.get("version"):
        return {"required": True, **detail}
    return None


def describe(terms: dict[str, Any]) -> str:
    return (
        f"This gateway asks you to accept its terms (version {terms.get('version')}) before your first job:\n"
        f"  Terms of service: {terms.get('terms_url')}\n"
        f"  Privacy notice:   {terms.get('privacy_url')}\n"
        f"  Risk notice:      {terms.get('risk_url')}"
    )


def agreed(text: str | None) -> bool:
    return (text or "").strip().lower() == AGREE.lower()


def resolve(
    terms: dict[str, Any] | None,
    store: TermsStore,
    flag: str = "",
    ask: Callable[[dict[str, Any]], bool] | None = None,
) -> str:
    """The version to send as `accept_terms` ("" if none is needed or known).

    `flag`: a version accepted up front (`--accept-terms`). `ask(terms)`:
    shows the terms and returns True only if the person typed `I agree`;
    None for non-interactive callers. Raises TermsNotAccepted when the
    gateway needs a version that hasn't been accepted."""
    if not terms or not terms.get("required"):
        return flag  # not needed, or the gateway can't be asked: send what we were given
    version = str(terms.get("version") or "")
    url = str(terms.get("terms_url") or "")
    if flag:
        if flag != version:
            raise TermsNotAccepted(
                f"--accept-terms {flag} doesn't match this gateway's terms, version {version}. "
                f"Read {terms.get('terms_url')}, {terms.get('privacy_url')} and {terms.get('risk_url')}, "
                f"then pass --accept-terms {version}. Nothing was paid.")
        store.accept(url, version)
        return version
    if store.accepted(url) == version:
        return version
    if ask is None:
        raise TermsNotAccepted(
            describe(terms) + f"\nRead them, then pass --accept-terms {version} to accept. Nothing was paid.")
    if not ask(terms):
        raise TermsNotAccepted("terms not accepted; nothing was paid")
    store.accept(url, version)
    return version


def ask_on_terminal(terms: dict[str, Any], input_fn: Callable[[str], str] | None = None,
                    out=None) -> bool:
    """Print the terms' links and ask for `I agree` (any other answer: no)."""
    out = out or sys.stderr
    input_fn = input_fn or input
    print(describe(terms), file=out)
    try:
        answer = input_fn(f"Type '{AGREE}' to accept, anything else to stop: ")
    except EOFError:
        return False
    return agreed(answer)

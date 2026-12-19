"""Encrypted key files: wallet files and node keys at rest.

A sealed file is JSON with the original content encrypted inside:

    {"haruhi_keyfile": 1, "kdf": "scrypt", "n": 131072, "r": 8, "p": 1,
     "salt": "<hex>", "nonce": "<hex>", "ciphertext": "<hex>"}

The key is scrypt(passphrase, salt); the content is AES-256-GCM with the
fixed header above as associated data, so a changed parameter fails to open
instead of silently weakening the file.

Where the passphrase comes from, in order:

1. HARUHI_PASSPHRASE_FILE: a file holding it (services; on the box a
   root-only file mounted as a Docker secret). Trailing newlines are dropped.
2. A prompt, when stdin is a terminal (the wallet commands).

Writing: with a passphrase, files are written sealed, and a plaintext file
is sealed the next time it is saved. Without one, mainnet refuses to write
key material; testnet and regtest still write plaintext, as before.
"""

from __future__ import annotations

import getpass
import json
import os
import secrets
import sys
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from wallet import network, private_file

ENV_FILE = "HARUHI_PASSPHRASE_FILE"
FORMAT = 1
SCRYPT_N = 2**17  # 128 MiB, about half a second: done once per process per file
SCRYPT_R = 8
SCRYPT_P = 1
MIN_PASSPHRASE = 8


class KeyfileError(ValueError):
    pass


def is_sealed(raw: object) -> bool:
    return isinstance(raw, dict) and "haruhi_keyfile" in raw


def _derive(passphrase: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(passphrase.encode("utf-8"))


def _aad(header: dict) -> bytes:
    keys = ("haruhi_keyfile", "kdf", "n", "r", "p", "salt")
    return json.dumps({k: header[k] for k in keys}, sort_keys=True).encode()


class Sealer:
    """Seals and opens one file's content. Keeps the derived key, so saving
    the same file again costs no second scrypt run."""

    def __init__(self, passphrase: str) -> None:
        if len(passphrase) < MIN_PASSPHRASE:
            raise KeyfileError(f"a key passphrase needs at least {MIN_PASSPHRASE} characters")
        self._passphrase = passphrase
        self._cache: dict[tuple, bytes] = {}

    def _key(self, salt: bytes, n: int, r: int, p: int) -> bytes:
        k = (salt, n, r, p)
        if k not in self._cache:
            self._cache[k] = _derive(self._passphrase, salt, n, r, p)
        return self._cache[k]

    def open(self, sealed: dict) -> dict:
        if sealed.get("haruhi_keyfile") != FORMAT or sealed.get("kdf") != "scrypt":
            raise KeyfileError("unknown key file format")
        n, r, p = int(sealed["n"]), int(sealed["r"]), int(sealed["p"])
        if n < 2**14 or r < 8 or p < 1:
            raise KeyfileError("key file scrypt parameters are too weak")
        salt = bytes.fromhex(sealed["salt"])
        try:
            plain = AESGCM(self._key(salt, n, r, p)).decrypt(
                bytes.fromhex(sealed["nonce"]), bytes.fromhex(sealed["ciphertext"]), _aad(sealed))
        except InvalidTag:
            raise KeyfileError("wrong passphrase, or the key file was changed") from None
        self._last = (salt, n, r, p)
        return json.loads(plain)

    def seal(self, content: dict) -> dict:
        # Reuse the salt this file was opened with (same derived key); a new file gets a new one.
        salt, n, r, p = getattr(self, "_last", None) or (secrets.token_bytes(16), SCRYPT_N, SCRYPT_R, SCRYPT_P)
        self._last = (salt, n, r, p)
        header = {"haruhi_keyfile": FORMAT, "kdf": "scrypt", "n": n, "r": r, "p": p, "salt": salt.hex()}
        nonce = secrets.token_bytes(12)
        ct = AESGCM(self._key(salt, n, r, p)).encrypt(nonce, json.dumps(content).encode(), _aad(header))
        return {**header, "nonce": nonce.hex(), "ciphertext": ct.hex()}


def passphrase_from_env() -> str | None:
    path = os.getenv(ENV_FILE)
    if not path:
        return None
    try:
        text = Path(path).read_text(encoding="utf-8").rstrip("\r\n")
    except OSError as exc:
        raise KeyfileError(f"{ENV_FILE}={path} can't be read: {exc}") from None
    if not text:
        raise KeyfileError(f"{ENV_FILE}={path} is empty")
    return text


def prompt_passphrase(what: str, *, confirm: bool) -> str | None:
    if not sys.stdin.isatty():
        return None
    first = getpass.getpass(f"Passphrase for {what}: ")
    if confirm and getpass.getpass("Repeat it: ") != first:
        raise KeyfileError("the two passphrases differ")
    return first


def sealer_for(path: Path, *, sealed_on_disk: bool, prompt: bool) -> Sealer | None:
    """The sealer to read and write `path`, or None for plaintext.

    A sealed file always needs a passphrase. A plaintext or new file is
    sealed whenever a passphrase is available. A plaintext file can still be
    read on mainnet (to encrypt it); writing one there is refused.
    """
    pw = passphrase_from_env()
    mainnet = network.current().name == "mainnet"
    if pw is None and prompt and (sealed_on_disk or mainnet):
        pw = prompt_passphrase(str(path), confirm=not sealed_on_disk)
    if pw is None:
        if sealed_on_disk:
            raise KeyfileError(f"{path} is encrypted: set {ENV_FILE} or run in a terminal to type the passphrase")
        return None  # plaintext; write_json refuses it on mainnet
    return Sealer(pw)


def read_json(path: Path, *, prompt: bool = True, passphrase: str | None = None,
              raw: dict | None = None) -> tuple[dict, Sealer | None]:
    """Read a key file, sealed or not. Returns (content, sealer to write it back with).
    `passphrase`: opens a sealed file without asking (a page that took it).
    `raw`: the file's JSON already in hand (uploaded); `path` then only names it."""
    if raw is None:
        raw = json.loads(path.read_text(encoding="utf-8"))
    sealed = is_sealed(raw)
    if sealed and passphrase:
        sealer: Sealer | None = Sealer(passphrase)
    else:
        sealer = sealer_for(path, sealed_on_disk=sealed, prompt=prompt)
    return (sealer.open(raw) if sealed else raw), sealer


def write_json(path: Path, content: dict, sealer: Sealer | None) -> None:
    """Write a key file: sealed when there is a sealer, else plaintext (testnet only).

    Written to a temporary file first and renamed, with owner-only permissions
    (an explicit access list on Windows, which ignores the mode)."""
    if sealer is None and network.current().name == "mainnet":
        raise KeyfileError(f"mainnet keys must be encrypted: set {ENV_FILE} or run in a terminal")
    body = sealer.seal(content) if sealer else content
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = private_file.create(tmp)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(body, indent=2) + "\n")
    os.replace(tmp, path)

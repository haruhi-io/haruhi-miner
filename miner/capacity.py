"""Build capacity advertisements for the market matcher."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

from miner.share import evaluate_share
from proto.capacity import CapacityOffer, ModelOffer, hash_model_id

_hash_lock = threading.Lock()
_hash_cache: dict[tuple[str, int, int], str] = {}


def model_file_sha256(model_path: str | None) -> str | None:
    """SHA-256 of the weights file, or None if there is no readable file.

    Hashed once per file (size and mtime), then kept in memory and in a
    `<file>.sha256` stamp next to it, the same stamp `miner.launch` writes
    after checking a download. A stamp older than the file is ignored.
    """
    if not model_path:
        return None
    path = Path(model_path)
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    with _hash_lock:
        if key in _hash_cache:
            return _hash_cache[key]
        stamp = Path(str(path) + ".sha256")
        digest = None
        try:
            if stamp.is_file() and stamp.stat().st_mtime_ns >= st.st_mtime_ns:
                text = stamp.read_text("ascii").strip().lower()
                if len(text) == 64 and all(c in "0123456789abcdef" for c in text):
                    digest = text
        except (OSError, ValueError):
            digest = None
        if digest is None:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            try:
                stamp.write_text(digest, "ascii")
            except OSError:
                pass  # read-only model dir: hash again next start
        _hash_cache[key] = digest
        return digest


def _machine_ram_gb() -> float | None:
    """Total RAM as the OS reports it, or None if it can't be read."""
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:  # noqa: BLE001
        pass
    # Linux without psutil (the miner image): /proc/meminfo is always there.
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024**2), 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _detect_ram_gb() -> float:
    """RAM this miner advertises. MINER_RAM_GB can only lower the detected value.

    The figure is self-reported, so it is never a security boundary: rewards
    come from attested jobs, not from claimed RAM. Capping the override just
    keeps an honest miner from advertising a typo.
    """
    detected = _machine_ram_gb()
    env = os.getenv("MINER_RAM_GB")
    if env:
        wanted = float(env)
        return min(wanted, detected) if detected is not None else wanted
    if detected is not None:
        return detected
    return float(os.getenv("MINER_RAM_GB_DEFAULT", "8"))


def served_model_ids(model_id: str, model_path: str | None, backend: str) -> list[str]:
    """Every model id this miner may answer for. Used for its ad and to refuse other jobs.

    A mock backend serves only `pouw-mock` (or `pouw-mock-embed`), whatever
    it is named, so a test miner can never be matched to a paid model.

    A real model also answers to `sha256:<file hash>`, its catalog-free name:
    that is how a payer asks for weights the gateway's catalog doesn't list.
    """
    if backend == "mock":
        # The embedding mock keeps its own name, so it is only ever matched to embedding jobs.
        return ["pouw-mock-embed"] if model_id == "pouw-mock-embed" else ["pouw-mock"]
    ids = [model_id]
    extra = os.getenv("EXTRA_MODEL_IDS", "")
    ids.extend([x.strip() for x in extra.split(",") if x.strip()])
    # Map common GGUF stems to registry ids
    if model_path and "tinyllama" in model_path.lower():
        ids.append("tinyllama-1.1b-q4")
    digest = model_file_sha256(model_path)
    if digest:
        ids.append(hash_model_id(digest))
    return list(dict.fromkeys(ids))


def build_capacity_offer(
    *,
    miner_id: str,
    model_id: str,
    model_path: str | None,
    endpoint: str | None = None,
    backend: str = "mock",
) -> CapacityOffer:
    ram_gb = _detect_ram_gb()
    price = int(os.getenv("PRICE_ATOMS_PER_1K") or 50000)
    ids = served_model_ids(model_id, model_path, backend)
    # Every name here is the same loaded file, so each declares its hash. The
    # gateway matches `sha256:<hash>` requests on it and refuses a catalog id
    # whose pinned hash differs. The `sha256:` id itself is implied, not listed.
    digest = model_file_sha256(model_path) if backend != "mock" else None

    models: list[ModelOffer] = []
    for mid in ids:
        if mid.startswith("sha256:"):
            continue
        min_ram = float(os.getenv(f"MIN_RAM_{mid}", "0"))
        low = mid.lower()
        if "tinyllama" in low or "1.1b" in low:
            min_ram = max(min_ram, 2.0)
        elif "8b" in low:
            min_ram = max(min_ram, 10.0)
        elif "13b" in low:
            min_ram = max(min_ram, 16.0)
        models.append(ModelOffer(model_id=mid, min_ram_gb=min_ram, gguf_sha256=digest))

    ep = endpoint or os.getenv("MINER_PUBLIC_URL") or f"http://127.0.0.1:{os.getenv('PORT', '8200')}"
    share_env = os.getenv("SHARE_GB")
    requested = float(share_env) if share_env else None
    decision = evaluate_share(ram_gb, requested)
    return CapacityOffer(
        miner_id=miner_id,
        endpoint=ep,
        ram_gb=ram_gb,
        vram_gb=float(os.getenv("VRAM_GB") or 0) if int(os.getenv("N_GPU_LAYERS") or 0) else 0.0,
        models=models,
        price_atoms_per_1k_tokens=price,
        updated_at=time.time(),
        share_gb=float(decision["share_gb"]),
        share_eligible=bool(decision["accepted"]),
        earns_share_coins=bool(decision["earns_coins"]),
        payout_address=os.getenv("MINER_ADDRESS", ""),
    )
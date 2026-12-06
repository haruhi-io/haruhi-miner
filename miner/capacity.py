"""Build capacity advertisements for the market matcher."""

from __future__ import annotations

import os
import time
from pathlib import Path

from miner.share import evaluate_share
from proto.capacity import CapacityOffer, ModelOffer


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

    A mock backend serves only `pouw-mock`, whatever it is named, so a test
    miner can never be matched to a paid model.
    """
    if backend == "mock":
        return ["pouw-mock"]
    ids = [model_id]
    extra = os.getenv("EXTRA_MODEL_IDS", "")
    ids.extend([x.strip() for x in extra.split(",") if x.strip()])
    # Map common GGUF stems to registry ids
    if model_path and "tinyllama" in model_path.lower():
        ids.append("tinyllama-1.1b-q4")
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

    models: list[ModelOffer] = []
    for mid in ids:
        min_ram = float(os.getenv(f"MIN_RAM_{mid}", "0"))
        low = mid.lower()
        if "tinyllama" in low or "1.1b" in low:
            min_ram = max(min_ram, 2.0)
        elif "8b" in low:
            min_ram = max(min_ram, 10.0)
        elif "13b" in low:
            min_ram = max(min_ram, 16.0)
        models.append(ModelOffer(model_id=mid, min_ram_gb=min_ram, gguf_sha256=None))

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
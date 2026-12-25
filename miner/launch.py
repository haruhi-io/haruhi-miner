"""Join a Haruhi network as a miner: one command, no open ports.

    python -m miner.launch --gateway https://gateway.example
    docker run -v haruhi:/data -e GATEWAY_URL=https://gateway.example ghcr.io/<you>/haruhi-miner

First run:
  1. picks the model (MODEL_ID, default tinyllama-1.1b-q4) from the registry,
     downloads its GGUF from Hugging Face into MODELS_DIR and checks the
     pinned sha256 (a wrong file is deleted, never served)
  2. creates this miner's node key (DATA_DIR/node.json): the gateway names
     you after it, so nobody can pose as you
  3. uses MINER_ADDRESS for payouts, or creates a wallet in
     DATA_DIR/wallet.json and prints its address - back that file up
Then it loads the model and pulls jobs from the gateway.

Stopped from the dashboard, it starts without the model and takes no jobs
until Start is pressed there (miner/dashboard.py, "Stop mining").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path(os.getenv("MODEL_REGISTRY", ROOT / "config" / "model_registry.json"))


def registry_entry(model_id: str) -> dict:
    for m in json.loads(REGISTRY.read_text("utf-8"))["models"]:
        if m["model_id"] == model_id:
            return m
    raise SystemExit(f"model {model_id!r} is not in {REGISTRY}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model(model_id: str, models_dir: Path, log=print) -> Path:
    """Return a verified local GGUF for model_id, downloading it if needed."""
    entry = registry_entry(model_id)
    dl = entry.get("download")
    want = entry.get("gguf_sha256")
    if not dl or not want:
        raise SystemExit(
            f"{model_id!r} has no pinned download in the registry; set MODEL_PATH to your own GGUF"
        )
    path = models_dir / dl["file"]
    stamp = path.with_suffix(path.suffix + ".sha256")
    if path.is_file() and stamp.is_file() and stamp.read_text().strip() == want:
        return path  # verified on an earlier run
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        size = dl.get("size_bytes")
        log(f"[miner] downloading {dl['repo']}/{dl['file']}"
            + (f" ({size / 1e9:.2f} GB)" if size else "") + " ...")
        models_dir.mkdir(parents=True, exist_ok=True)
        path = Path(hf_hub_download(repo_id=dl["repo"], filename=dl["file"],
                                    revision=dl.get("revision"), local_dir=str(models_dir)))
    log("[miner] checking model hash ...")
    got = sha256_file(path)
    if got != want:
        path.unlink(missing_ok=True)
        raise SystemExit(f"model hash mismatch for {model_id}: got {got}, registry pins {want}. File deleted.")
    stamp.write_text(want)
    return path


def payout_address(data_dir: Path, log=print) -> str:
    addr = os.getenv("MINER_ADDRESS", "").strip()
    if addr:
        return addr
    from haruhi_wallet.store import WalletStore

    path = data_dir / "wallet.json"
    store = WalletStore(path)
    try:
        return store.get(label="miner").address
    except Exception:  # noqa: BLE001
        acct = store.create("miner")
        log(f"[miner] created payout wallet {acct.address}")
        log(f"[miner] its private key is in {path}: back that file up, it holds your coins")
        return acct.address


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gateway", default=os.getenv("GATEWAY_URL", ""),
                    help="gateway URL; several, comma-separated, to serve more than one")
    ap.add_argument("--model-id", default=os.getenv("MODEL_ID", "tinyllama-1.1b-q4"))
    ap.add_argument("--model-path", default=os.getenv("MODEL_PATH", ""))
    ap.add_argument("--data-dir", default=os.getenv("DATA_DIR", str(ROOT / "data" / "miner")))
    ap.add_argument("--models-dir", default=os.getenv("MODELS_DIR", str(ROOT / "models")))
    ap.add_argument("--prepare-only", action="store_true", help="download + verify, create keys, then exit")
    args = ap.parse_args(argv)
    if not args.gateway and not args.prepare_only:
        ap.error("set --gateway or GATEWAY_URL (the network's gateway, e.g. https://gateway.example)")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    from miner import dashboard

    saved = dashboard.apply_settings(data_dir)  # model/threads/slots/RAM chosen on the dashboard
    if saved:
        print(f"[miner] dashboard settings: {saved}")
    usual_model, picked, model_note = args.model_id, saved.get("model_id"), ""
    if picked and args.model_path:
        print(f"[miner] MODEL_PATH is set: serving that file, not {picked!r} picked on the dashboard")
    elif picked:
        args.model_id = picked
    dashboard_on = os.getenv("DASHBOARD", "1").strip().lower() not in ("0", "false", "no", "off")
    stopped = dashboard.stopped_requested(data_dir) and not args.prepare_only
    if stopped and not dashboard_on:
        print("[miner] it was stopped from the dashboard, but the dashboard is off: mining anyway")
        dashboard.mark_stopped(data_dir, False)
        stopped = False
    if stopped:
        model_path = None  # not loaded while stopped, nor downloaded
    else:
        model_path, model_note = _load_model(args, usual_model, dashboard, data_dir)

    from shard.transport import NodeIdentity

    identity = NodeIdentity.load_or_create(data_dir / "node.json")
    address = payout_address(data_dir)
    print(f"[miner] node key {identity.node_id[:16]}...  payout {address}")
    if args.prepare_only:
        print(f"[miner] ready: {model_path}")
        return 0

    os.environ["MINER_ADDRESS"] = address
    os.environ.setdefault("TRACE_DIR", str(data_dir / "traces"))  # spot-check traces survive a restart
    from miner.pull_client import PullClient
    from miner.worker import MinerWorker

    worker = MinerWorker(
        miner_id=f"m-{identity.node_id[:16]}",
        model_path=str(model_path) if model_path else "",
        model_id=args.model_id,
        require_gguf=not stopped,
        payout_address=address,
        identity=identity,
    )
    wallet = _local_wallet_for(address, data_dir / "wallet.json")
    if wallet is not None:
        from haruhi_wallet.store import WalletStore

        store = WalletStore(wallet)
        worker.authorize_payout(store.keypair(next(a.label for a in store.accounts if a.address == address)))
    elif worker.payout_auth is not None:
        from proto.signing import miner_auth_ok

        if not miner_auth_ok(identity.node_id, address, *worker.payout_auth):
            print("[miner] MINER_AUTH does not authorise this node key for MINER_ADDRESS: the chain will "
                  f"refuse this miner's work. Make it again with --node-key {identity.node_id}.")
    else:
        print("[miner] MINER_ADDRESS's key isn't on this machine and MINER_AUTH isn't set: once the network "
              "spot-checks work, it will refuse this miner's jobs. On the machine holding that key run "
              f"`python -m wallet authorize-miner --node-key {identity.node_id}` and set MINER_AUTH here.")
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except ValueError:  # not the main thread
            pass
    restart = threading.Event()

    def request_restart() -> None:
        # Drain first: stop taking jobs, finish the ones in hand, then start
        # again. Killing a job mid-run makes its sender wait for a timeout.
        print("[miner] restart requested: finishing jobs in hand ...")
        restart.set()
        stop.set()

    # More than one gateway: no single operator controls this miner's work.
    gateways = [g.strip().rstrip("/") for g in args.gateway.split(",") if g.strip()]
    chains = [c.strip() for c in os.getenv("CHAIN_URL", "").split(",") if c.strip()]
    if stopped:
        # Nothing to drain: no jobs in hand. Reveals for earlier jobs keep going.
        if not _start_dashboard(dashboard, worker, dashboard.StoppedPull(worker.miner_id), gateways, chains,
                                address, data_dir, request_restart, stopped=True,
                                model_locked=bool(args.model_path)):
            dashboard.mark_stopped(data_dir, False)
            print("[miner] the dashboard can't start, so it couldn't be started again from there: mining")
            dashboard.restart_process()
        _start_reveals(worker, chains + [g + "/chain" for g in gateways], stop)
        print("[miner] stopped from the dashboard: no model loaded, no jobs taken. "
              "Press Start mining there to start again; Ctrl+C to quit")
        stop.wait()
        if restart.is_set():
            print("[miner] restarting")
            dashboard.restart_process()
        return 0
    pulls = [PullClient(worker, g, identity) for g in gateways]
    pull = pulls[0]
    _start_dashboard(dashboard, worker, dashboard.AllPulls(pulls), gateways, chains, address, data_dir,
                     request_restart, model_locked=bool(args.model_path), model_note=model_note)
    _start_validator(address, data_dir, gateways, stop, worker)
    _start_reveals(worker, chains + [g + "/chain" for g in gateways], stop)
    print(f"[miner] serving {args.model_id} with {worker.parallel} slots on {len(gateways)} gateway(s); "
          "Ctrl+C to stop")
    extra = [threading.Thread(target=p.run, args=(stop,), name=f"gateway-{i}", daemon=True)
             for i, p in enumerate(pulls[1:], start=1)]
    for t in extra:
        t.start()
    pull.run(stop)
    for t in extra:
        t.join(timeout=pull.wait_s + 120)
    if restart.is_set():
        print("[miner] restarting")
        dashboard.restart_process()
    return 0


def _start_reveals(worker, chain_url: list[str], stop: threading.Event) -> None:
    """Post spot-check reveals for the jobs the chain selects (proto/trace.py)."""
    def loop() -> None:
        while not stop.wait(20):
            try:
                n = worker.post_due_reveals(chain_url)
                if n:
                    print(f"[miner] posted {n} spot-check reveal(s)")
            except Exception as exc:  # noqa: BLE001 - chain unreachable: try again
                print(f"[miner] could not check for spot checks: {exc}")

    threading.Thread(target=loop, name="reveals", daemon=True).start()


def _start_validator(address: str, data_dir: Path, gateways: list[str], stop: threading.Event,
                     worker=None) -> None:
    """Judge jobs as `address` when this machine holds its key.
    The chain draws committees from addresses that did recent work, so the
    payout key is the validator key. VALIDATE=0 turns it off."""
    if os.getenv("VALIDATE", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    wallet = _local_wallet_for(address, data_dir / "wallet.json")
    if wallet is None:
        print("[validator] off: the payout key is not on this machine (MINER_ADDRESS is external)")
        return
    from validator.pull_client import ValidatorClient
    from haruhi_wallet.store import WalletStore

    store = WalletStore(wallet)
    label = next(a.label for a in store.accounts if a.address == address)
    # Spot checks recompute other miners' logits with this machine's own model,
    # and an embedding miner recomputes embedding answers (docs/BUILDERS.md).
    ValidatorClient(store.keypair(label), gateways,
                    checker=worker.spot_check if worker is not None else None,
                    embedder=worker.embed_vectors if worker is not None else None).start(stop)


def _local_wallet_for(address: str, wallet: Path) -> Path | None:
    """The local wallet file, if it holds the payout key (MINER_ADDRESS may be anyone's)."""
    if not wallet.is_file():
        return None
    from haruhi_wallet.store import WalletStore

    try:
        return wallet if any(a.address == address for a in WalletStore(wallet).accounts) else None
    except Exception:  # noqa: BLE001
        return None


def _load_model(args, usual_model: str, dashboard, data_dir: Path) -> tuple[Path, str]:
    """The GGUF to serve, and a note for the dashboard if a pick was dropped.

    A model picked on the dashboard that won't download or verify (no disk
    space, network, hash) is forgotten and the usual model (MODEL_ID) loads
    instead: the miner must still start, or the page to undo it never comes up.
    """
    if args.model_path:
        return Path(args.model_path), ""
    models_dir = Path(args.models_dir)
    if args.model_id == usual_model:
        return ensure_model(args.model_id, models_dir), ""  # nothing to fall back to
    try:
        return ensure_model(args.model_id, models_dir), ""
    except (SystemExit, Exception) as exc:  # noqa: BLE001
        note = f"Couldn't load {args.model_id} ({exc}); went back to {usual_model}."
        print(f"[miner] {note}")
        dashboard.forget_setting(data_dir, "model_id")
        args.model_id = usual_model
        return ensure_model(usual_model, models_dir), note


def _start_dashboard(dashboard, worker, pull, gateways: list[str], chains: list[str], address: str,
                     data_dir: Path, restart, stopped: bool = False, model_locked: bool = False,
                     model_note: str = "") -> bool:
    if os.getenv("DASHBOARD", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    from miner.capacity import _machine_ram_gb

    host = os.getenv("DASHBOARD_HOST", "127.0.0.1")
    port = int(os.getenv("DASHBOARD_PORT") or 8765)
    from miner.route import Route

    route = Route(gateways, chains)
    gateway, chain_url = route.fallback
    state = dashboard.MinerState(
        worker=worker,
        pull=pull,
        gateway=", ".join(gateways),
        chain_url=chain_url,
        payout_address=address,
        data_dir=data_dir,
        wallet_path=_local_wallet_for(address, data_dir / "wallet.json"),
        machine_ram_gb=_machine_ram_gb(),
        frontier_url=os.getenv("FRONTIER_TRACKER_URL", ""),
        frontier_link=os.getenv("FRONTIER_TRACKER_LINK", ""),
        stopped=stopped,
        model_locked=model_locked,
        model_note=model_note,
        route=route,
    )
    from miner import ask

    state.ask = ask.from_env(gateway=gateway, chain_url=chain_url, payout_address=address,
                             wallet_path=state.wallet_path, data_dir=data_dir, route=route)
    try:
        dashboard.start(state, host, port, restart=restart)
    except OSError as exc:  # port taken: mining matters more than the page
        print(f"[miner] dashboard off: can't listen on {host}:{port} ({exc})")
        return False
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"[miner] dashboard: http://{shown}:{port}")
    return True


if __name__ == "__main__":
    sys.exit(main())

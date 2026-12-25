"""CLI: python -m wallet create|restore|seed|address|balance|list|send|pay|proxy|dispute|bond|unbond|history|encrypt"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

from haruhi_wallet.address import is_valid_address
from haruhi_wallet.store import WalletStore

ATOMS_PER_COIN = 100_000_000
# The chain's default MIN_TX_FEE_ATOMS (chain/node.py); a send below it is refused.
DEFAULT_FEE_ATOMS = 1000
# The public gateways, tried in this order until one answers.
DEFAULT_GATEWAYS = "https://gateway.haruhi.io,https://gateway2.haruhi.io"


def _store(path: str | None) -> WalletStore:
    return WalletStore(path or os.getenv("WALLET_PATH", "data/wallet.json"))


_SEED_WARNING = (
    "WRITE THESE WORDS DOWN, in order, and keep them offline. They restore every\n"
    "account in this wallet. Anyone who sees them can spend your coins."
)


def cmd_create(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    new_seed = not store.has_seed()
    acct = store.create(args.label)
    if new_seed:
        print(f"{_SEED_WARNING}\n\n  {store.mnemonic}\n", file=sys.stderr)
    print(json.dumps({"label": acct.label, "address": acct.address, "path": acct.path}, indent=2))


def cmd_restore(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    phrase = args.phrase or input("Seed phrase: ")
    accts = store.restore(phrase, accounts=args.accounts)
    rows = [{"label": a.label, "address": a.address, "path": a.path} for a in accts]
    print(json.dumps(rows, indent=2))


def cmd_seed(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    if not store.has_seed():
        raise SystemExit("this wallet has no seed phrase (made before seed phrases, or empty)")
    print(f"{_SEED_WARNING}\n", file=sys.stderr)
    print(store.mnemonic)


def cmd_address(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    acct = store.get(label=args.label)
    print(acct.address)


def cmd_list(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    rows = [{"label": a.label, "address": a.address} for a in store.accounts]
    print(json.dumps(rows, indent=2))


def cmd_balance(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    if args.address:
        address = args.address
        if not is_valid_address(address):
            raise SystemExit(f"invalid pouw address: {address}")
    else:
        address = store.get(label=args.label).address

    chain = (args.chain or os.getenv("CHAIN_URL", "http://127.0.0.1:8332")).rstrip("/")
    ledger = args.ledger or os.getenv("LEDGER_PATH")

    atoms = 0
    source = "none"
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{chain}/wallet/balance/{address}")
            if resp.status_code == 200:
                atoms = int(resp.json().get("atoms", 0))
                source = "chain"
    except Exception:  # noqa: BLE001
        pass

    if source == "none" and ledger:
        from ledger.rewards import RewardLedger

        rl = RewardLedger(ledger)
        atoms = rl.balance(address)
        rl.close()
        source = "ledger"

    print(
        json.dumps(
            {
                "address": address,
                "atoms": atoms,
                "coins": atoms / ATOMS_PER_COIN,
                "source": source,
            },
            indent=2,
        )
    )


def cmd_validate(args: argparse.Namespace) -> None:
    ok = is_valid_address(args.address)
    print(json.dumps({"address": args.address, "valid": ok}))
    raise SystemExit(0 if ok else 1)


def cmd_send(args: argparse.Namespace) -> None:
    from haruhi_wallet.keys import Keypair
    from haruhi_wallet.tx import build_signed_transfer

    store = _store(args.wallet)
    acct = store.get(label=args.label)
    to_address = args.to
    if not is_valid_address(to_address):
        # allow sending to a local label
        try:
            to_address = store.get(label=args.to).address
        except KeyError as exc:
            raise SystemExit(f"invalid to address/label: {args.to}") from exc

    chain = (args.chain or os.getenv("CHAIN_URL", "http://127.0.0.1:8332")).rstrip("/")
    atoms = int(round(float(args.coins) * ATOMS_PER_COIN)) if args.coins is not None else int(args.atoms)
    fee_atoms = int(round(float(args.fee_coins) * ATOMS_PER_COIN)) if args.fee_coins is not None else int(args.fee_atoms)

    with httpx.Client(timeout=10.0) as client:
        nonce_resp = client.get(f"{chain}/wallet/nonce/{acct.address}")
        nonce_resp.raise_for_status()
        nonce = int(nonce_resp.json()["next_nonce"])  # counts transfers still in the mempool
        kp = Keypair(acct.private_key_hex, acct.public_key_hex)
        tx = build_signed_transfer(
            keypair=kp,
            from_address=acct.address,
            to_address=to_address,
            atoms=atoms,
            nonce=nonce,
            fee_atoms=fee_atoms,
            memo=args.memo or "",
        )
        resp = client.post(f"{chain}/tx/send", json=tx.model_dump())
        if resp.status_code >= 400:
            raise SystemExit(resp.text)
        print(json.dumps(resp.json(), indent=2))


def _wallet_path(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "wallet", None) or os.getenv("WALLET_PATH", "data/wallet.json"))


def _gateways(args: argparse.Namespace) -> list[str]:
    """--gateway, else $GATEWAY_URL, else our public gateways, in the order to try them."""
    text = args.gateway or os.getenv("GATEWAY_URL") or DEFAULT_GATEWAYS
    gateways = [g.strip().rstrip("/") for g in text.split(",") if g.strip()]
    if not gateways:
        raise SystemExit("no gateway given: set --gateway or GATEWAY_URL")
    return gateways


def _first_terms(gateways: list[str]) -> dict | None:
    """The terms of the first gateway that answers (None if none does)."""
    for gw in gateways:
        terms = _gateway_terms(gw)
        if terms is not None:
            return terms
    return None


def _gateway_terms(gateway: str) -> dict | None:
    from wallet.terms import fetch_terms

    with httpx.Client(timeout=10.0) as client:
        return fetch_terms(gateway, client)


def cmd_pay(args: argparse.Namespace) -> None:
    """Ask a model something and pay the miner from this wallet (self-pay)."""
    from wallet import terms as tos
    from wallet.selfpay import GatewayError, SelfPayRefused, pay_and_run

    store = _store(args.wallet)
    acct = store.get(label=args.label)
    gateways = _gateways(args)
    chain_url = args.chain or os.getenv("CHAIN_URL")
    if not chain_url:
        chain_url = [g + "/chain" for g in gateways]  # each job uses the first that answers
        print("[note] checking against the gateway's own view of the chain; pass --chain <a node you "
              "trust> so the gateway can't choose what this wallet sees", file=sys.stderr)
    prompt = args.prompt if args.prompt != "-" else sys.stdin.read()
    if args.max_coins is None and args.yes:
        raise SystemExit("--yes needs --max-coins: the most you agree to pay without being asked")
    max_atoms = int(round(args.max_coins * ATOMS_PER_COIN)) if args.max_coins is not None else 10**18

    def confirm(prepared: dict) -> bool:
        price = prepared["price"]
        print(
            f"{prepared['job']['model_id']} on miner {prepared['miner_id']}: "
            f"{price['total_atoms'] / ATOMS_PER_COIN:.8f} HRH "
            f"({price['to_miner_atoms'] / ATOMS_PER_COIN:.8f} to the miner, "
            f"{price['burn_atoms'] / ATOMS_PER_COIN:.8f} burned). "
            f"Paid only if the answer passes validation.",
            file=sys.stderr,
        )
        if args.yes:
            return True
        return input("Pay? [y/N] ").strip().lower() in ("y", "yes")

    # Terms (clickwrap): asked before anything is prepared, and again if the
    # gateway's version changed. --accept-terms accepts without the prompt.
    terms_store = tos.TermsStore(tos.store_path_for(_wallet_path(args)))
    ask = None if args.yes else tos.ask_on_terminal
    try:
        accept = tos.resolve(_first_terms(gateways), terms_store, args.accept_terms or "", ask)
        for attempt in range(2):
            try:
                out = pay_and_run(
                    gateways,
                    chain_url=chain_url,
                    keypair=store.keypair(args.label),
                    address=acct.address,
                    messages=[{"role": "user", "content": prompt}],
                    model=args.model,
                    max_tokens=args.max_tokens,
                    max_atoms=max_atoms,
                    confirm=confirm,
                    seal=args.seal,
                    pick_miner=True if args.pick_miner else None,
                    accept_terms=accept,
                )
                break
            except GatewayError as exc:
                needed = tos.terms_from_error(exc)
                if needed is None or attempt:
                    raise
                # The gateway that took the job wants (other) terms: nothing was signed yet.
                accept = tos.resolve(needed, terms_store, "", ask)
    except tos.TermsNotAccepted as exc:
        raise SystemExit(str(exc)) from exc
    except (GatewayError, SelfPayRefused) as exc:
        raise SystemExit(str(exc)) from exc
    if args.save:
        Path(args.save).write_text(json.dumps(out["pouw"]["record"], indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(out, indent=2))
        return
    print(out["choices"][0]["message"]["content"])
    p = out.get("pouw", {})
    used = (p.get("record") or {}).get("gateway")
    if used and used != gateways[0]:
        print(f"[note] {gateways[0]} couldn't take the job; it went through {used}", file=sys.stderr)
    for problem in (p.get("verified") or {}).get("problems", []):
        print(f"[warning] {problem}", file=sys.stderr)
    print(f"\n[paid {p.get('charged_atoms', 0) / ATOMS_PER_COIN:.8f} HRH, payment {p.get('payment_txid', '')}]",
          file=sys.stderr)


def cmd_proxy(args: argparse.Namespace) -> None:
    """Serve an OpenAI-compatible endpoint on this machine that pays from this wallet."""
    from wallet import terms as tos
    from wallet.proxy import DEFAULT_PORT, Proxy, ProxyConfig, load_token, serve

    store = _store(args.wallet)
    acct = store.get(label=args.label)
    gateways = _gateways(args)
    chain_url = args.chain or os.getenv("CHAIN_URL")
    if not chain_url:
        chain_url = [g + "/chain" for g in gateways]  # each job uses the first that answers
        print("[note] checking answers against the gateway's own view of the chain; pass --chain <a node "
              "you trust> so the gateway can't choose what this wallet sees", file=sys.stderr)
    if args.max_coins is None or args.max_coins <= 0:
        raise SystemExit("--max-coins is required: the most one request may cost (the wallet won't sign above it)")
    wallet_path = Path(args.wallet or os.getenv("WALLET_PATH", "data/wallet.json"))
    token = args.token or os.getenv("HARUHI_PROXY_TOKEN") or load_token(
        wallet_path.with_name(wallet_path.name + ".proxy-token"))
    # Non-interactive: the gateway's terms must already be accepted, by
    # --accept-terms or earlier with `wallet pay`. No prompt here.
    terms_store = tos.TermsStore(tos.store_path_for(wallet_path))
    terms = _first_terms(gateways)
    try:
        accept = tos.resolve(terms, terms_store, args.accept_terms or "", None)
    except tos.TermsNotAccepted as exc:
        raise SystemExit(f"{exc}\nThe proxy can't ask; start it again with --accept-terms VERSION.") from exc
    if terms is None and not accept:
        print("[note] couldn't ask the gateway for its terms; if it requires them, requests will be refused "
              "until you restart with --accept-terms VERSION", file=sys.stderr)
    cfg = ProxyConfig(
        gateways=gateways, chain_url=chain_url, keypair=store.keypair(args.label), address=acct.address,
        token=token, max_atoms=int(round(args.max_coins * ATOMS_PER_COIN)),
        budget_atoms=int(round(args.budget_coins * ATOMS_PER_COIN)) if args.budget_coins else None,
        model=args.model, max_tokens_cap=args.max_tokens_cap, seal=args.seal, pick_miner=args.pick_miner,
        embed_model=args.embed_model, embed_tokens_per_char=args.embed_tokens_per_char,
        save_dir=Path(args.save_dir) if args.save_dir else None, accept_terms=accept,
    )
    port = args.port or DEFAULT_PORT
    server = serve(Proxy(cfg), args.host, port)
    # 0.0.0.0 inside Docker: the client still reaches it through the published port on localhost.
    shown = "localhost" if args.host in ("127.0.0.1", "::1", "0.0.0.0", "::") else args.host
    print(f"Paying from {acct.address} (label {args.label!r}); at most {args.max_coins} HRH a request"
          + (f", {args.budget_coins} HRH in all" if args.budget_coins else "") + ".", file=sys.stderr)
    print(f"OpenAI base URL: http://{shown}:{port}/v1", file=sys.stderr)
    print(f"API key:         {token}", file=sys.stderr)
    print("Ctrl+C stops it.", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def cmd_dispute(args: argparse.Namespace) -> None:
    """Ask an audit panel to re-judge an answer saved with `pay --save`."""
    from wallet.selfpay import GatewayError, SelfPayRefused, dispute

    store = _store(args.wallet)
    record = json.loads(Path(args.record).read_text(encoding="utf-8"))
    gateway = (args.gateway or record.get("gateway") or os.getenv("GATEWAY_URL", "")).rstrip("/")
    chain_url = args.chain or os.getenv("CHAIN_URL") or gateway + "/chain"
    try:
        out = dispute(gateway, chain_url, record, store.get(label=args.label).address)
    except (GatewayError, SelfPayRefused) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(out, indent=2))


def cmd_bond(args: argparse.Namespace) -> None:
    """Lock (bond) or start withdrawing (unbond) a validator deposit, or show it."""
    from wallet.bond import build_signed_bond

    store = _store(args.wallet)
    acct = store.get(label=args.label)
    chain = (args.chain or os.getenv("CHAIN_URL", "http://127.0.0.1:8332")).rstrip("/")
    with httpx.Client(timeout=10.0) as client:
        if args.coins is None:
            resp = client.get(f"{chain}/bond/{acct.address}")
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2))
            return
        nonce = int(client.get(f"{chain}/wallet/nonce/{acct.address}").json()["next_nonce"])
        tx = build_signed_bond(
            keypair=store.keypair(args.label), from_address=acct.address, kind=args.cmd,
            atoms=int(round(args.coins * ATOMS_PER_COIN)), nonce=nonce, fee_atoms=args.fee_atoms,
        )
        resp = client.post(f"{chain}/bond/send", json=tx.model_dump())
        if resp.status_code >= 400:
            raise SystemExit(resp.text)
        print(json.dumps(resp.json(), indent=2))


def cmd_authorize_miner(args: argparse.Namespace) -> None:
    """Let a miner's node key mine for this address (needed when the miner
    doesn't hold the address's key). Prints the value for its MINER_AUTH."""
    from proto.signing import miner_auth_message, sign_with

    store = _store(args.wallet)
    acct = store.get(label=args.label)
    pub, sig = sign_with(store.keypair(args.label), miner_auth_message(args.node_key, acct.address))
    print(f"MINER_ADDRESS={acct.address}")
    print(f"MINER_AUTH={pub}:{sig}")


def cmd_authorize_sealer(args: argparse.Namespace) -> None:
    """Let a sealing node's key seal blocks for this address
    (docs/pouw.md "Who seals"), so the node never holds this address's key.
    Prints an entry for the node's SEALER_AUTH (comma-separate several)."""
    from proto.signing import sealer_auth_message, sign_with

    store = _store(args.wallet)
    acct = store.get(label=args.label)
    pub, sig = sign_with(store.keypair(args.label), sealer_auth_message(args.sealer_key, acct.address))
    print(f"# seals for {acct.address}")
    print(f"SEALER_AUTH={pub}:{sig}")


def cmd_history(args: argparse.Namespace) -> None:
    store = _store(args.wallet)
    address = args.address or store.get(label=args.label).address
    chain = (args.chain or os.getenv("CHAIN_URL", "http://127.0.0.1:8332")).rstrip("/")
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{chain}/wallet/history/{address}", params={"limit": args.limit})
        resp.raise_for_status()
        print(json.dumps(resp.json(), indent=2))


def cmd_encrypt(args: argparse.Namespace) -> None:
    """Encrypt a wallet file or node key with a passphrase, or change its passphrase.

    The current passphrase (if the file is already encrypted) comes from
    HARUHI_PASSPHRASE_FILE or a prompt; the new one from --new-passphrase-file
    or a prompt."""
    from haruhi_wallet import keyfile

    path = Path(args.file or getattr(args, "wallet", None) or os.getenv("WALLET_PATH", "data/wallet.json"))
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    content, _ = keyfile.read_json(path)
    if args.new_passphrase_file:
        new = Path(args.new_passphrase_file).read_text(encoding="utf-8").rstrip("\r\n")
    else:
        new = keyfile.prompt_passphrase(f"{path} (new)", confirm=True)
        if new is None:
            raise SystemExit("no terminal to type a passphrase in: use --new-passphrase-file")
    content.pop("warning", None)
    keyfile.write_json(path, content, keyfile.Sealer(new))
    print(f"{path} is encrypted. Services read the passphrase from the file named in {keyfile.ENV_FILE}.")


def _add_wallet_path(p: argparse.ArgumentParser) -> None:
    # SUPPRESS: when omitted here, keep a --wallet given before the subcommand
    # instead of overwriting it with None.
    p.add_argument("--wallet", default=argparse.SUPPRESS, help="Path to wallet.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wallet", description="PoUW wallet")
    parser.add_argument("--wallet", help="Path to wallet.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create a new post-quantum (Ed25519 + ML-DSA-65) account "
                              "(makes a seed phrase the first time)")
    _add_wallet_path(p_create)
    p_create.add_argument("--label", default="default")
    p_create.set_defaults(func=cmd_create)

    p_restore = sub.add_parser("restore", help="Restore a wallet from a seed phrase into a new file")
    _add_wallet_path(p_restore)
    p_restore.add_argument("--phrase", help="Seed phrase (omit to type it at a prompt, keeping it out of shell history)")
    p_restore.add_argument("--accounts", type=int, default=1, help="How many accounts to derive (default 1)")
    p_restore.set_defaults(func=cmd_restore)

    p_seed = sub.add_parser("seed", help="Show this wallet's seed phrase")
    _add_wallet_path(p_seed)
    p_seed.set_defaults(func=cmd_seed)

    p_addr = sub.add_parser("address", help="Show address for a label")
    _add_wallet_path(p_addr)
    p_addr.add_argument("--label", default="default")
    p_addr.set_defaults(func=cmd_address)

    p_list = sub.add_parser("list", help="List accounts")
    _add_wallet_path(p_list)
    p_list.set_defaults(func=cmd_list)

    p_bal = sub.add_parser("balance", help="Show balance")
    _add_wallet_path(p_bal)
    p_bal.add_argument("--label", default="default")
    p_bal.add_argument("--address")
    p_bal.add_argument("--chain", help="Chain node base URL")
    p_bal.add_argument("--ledger", help="Fallback ledger sqlite path")
    p_bal.set_defaults(func=cmd_balance)

    p_val = sub.add_parser("validate", help="Validate address format")
    p_val.add_argument("address")
    p_val.set_defaults(func=cmd_validate)

    p_send = sub.add_parser("send", help="Sign and broadcast a transfer")
    _add_wallet_path(p_send)
    p_send.add_argument("--label", default="default", help="Sender label")
    p_send.add_argument("--to", required=True, help="Destination address (haruhi1… on mainnet, testhrh1… on testnet) or local label")
    p_send.add_argument("--coins", type=float, help="Amount in coins")
    p_send.add_argument("--atoms", type=int, default=0, help="Amount in atoms (if --coins omitted)")
    p_send.add_argument("--fee-coins", type=float, dest="fee_coins")
    p_send.add_argument("--fee-atoms", type=int, default=DEFAULT_FEE_ATOMS, dest="fee_atoms",
                        help=f"default {DEFAULT_FEE_ATOMS}, the chain's minimum")
    p_send.add_argument("--chain", help="Chain node base URL")
    p_send.add_argument("--memo", help="Up to 64 printable ASCII characters the receiver sees "
                        "(e.g. an exchange's deposit tag). Public on chain")
    p_send.set_defaults(func=cmd_send)

    p_pay = sub.add_parser("pay", help="Ask a model something, paying the miner from this wallet")
    _add_wallet_path(p_pay)
    p_pay.add_argument("prompt", help="What to ask ('-' reads it from stdin)")
    p_pay.add_argument("--label", default="default", help="Paying account label")
    p_pay.add_argument("--gateway", help="Gateway URL, or several comma-separated to fall back on "
                       "(default $GATEWAY_URL or both public gateways)")
    p_pay.add_argument("--chain", help="Chain URL to check the answer's validators against "
                       "(default $CHAIN_URL or <gateway>/chain)")
    p_pay.add_argument("--model", help="Model id (default: the gateway's default; pouw-auto = largest within budget)")
    p_pay.add_argument("--max-tokens", type=int, default=256, dest="max_tokens")
    p_pay.add_argument("--max-coins", type=float, dest="max_coins",
                       help="Most HRH to pay; the wallet refuses to sign above it")
    p_pay.add_argument("--yes", action="store_true", help="Don't ask before paying (needs --max-coins)")
    p_pay.add_argument("--json", action="store_true", help="Print the whole response")
    p_pay.add_argument("--seal", action="store_true",
                       help="Encrypt the prompt so only the miner and its validators can read it "
                       "(the wallet then also picks the miner)")
    p_pay.add_argument("--pick-miner", action="store_true", dest="pick_miner",
                       help="Let this wallet, not the gateway, choose the miner (by work on chain)")
    p_pay.add_argument("--save", help="Write the job and answer to this file, to `dispute` later")
    p_pay.add_argument("--accept-terms", dest="accept_terms", metavar="VERSION",
                       help="Accept the gateway's terms of this version without being asked "
                       "(for scripts; read them first: GET <gateway>/v1/terms lists the links)")
    p_pay.set_defaults(func=cmd_pay)

    p_proxy = sub.add_parser("proxy", help="Serve an OpenAI-compatible endpoint on this machine that pays "
                             "each request from this wallet")
    _add_wallet_path(p_proxy)
    p_proxy.add_argument("--label", default="default", help="Paying account label")
    p_proxy.add_argument("--max-coins", type=float, dest="max_coins",
                         help="Required: most HRH one request may cost; the wallet refuses to sign above it")
    p_proxy.add_argument("--budget-coins", type=float, dest="budget_coins",
                         help="Most HRH to spend in all before the proxy refuses further requests")
    p_proxy.add_argument("--gateway", help="Gateway URL, or several comma-separated to fall back on "
                         "(default $GATEWAY_URL or both public gateways)")
    p_proxy.add_argument("--chain", help="Chain URL to check answers against (default $CHAIN_URL or <gateway>/chain)")
    p_proxy.add_argument("--host", default="127.0.0.1",
                         help="Address to listen on (default 127.0.0.1: only this machine)")
    p_proxy.add_argument("--port", type=int, help="Port (default 8402)")
    p_proxy.add_argument("--token", help="API key clients must send (default: made once and kept in "
                         "<wallet>.proxy-token, or $HARUHI_PROXY_TOKEN)")
    p_proxy.add_argument("--model", help="Model for requests naming one the network doesn't serve "
                         "(default pouw-auto: the largest within --max-coins)")
    p_proxy.add_argument("--max-tokens-cap", type=int, default=1024, dest="max_tokens_cap",
                         help="Most tokens one answer may have (default 1024)")
    p_proxy.add_argument("--embed-model", dest="embed_model",
                         help="Embedding model for /v1/embeddings requests naming one the network doesn't "
                         "serve (default: the gateway's default embedding model)")
    p_proxy.add_argument("--embed-tokens-per-char", type=float, default=0.5, dest="embed_tokens_per_char",
                         help="Input tokens paid for per character of an embedding request (default 0.5; "
                         "the miner refuses input longer than what was paid for)")
    p_proxy.add_argument("--seal", action="store_true", help="Encrypt each prompt for the chosen miner")
    p_proxy.add_argument("--pick-miner", action="store_true", dest="pick_miner",
                         help="Let this wallet, not the gateway, choose the miner")
    p_proxy.add_argument("--save-dir", dest="save_dir",
                         help="Keep each job and answer here, to `dispute` later")
    p_proxy.add_argument("--accept-terms", dest="accept_terms", metavar="VERSION",
                         help="Accept the gateway's terms of this version (needed when the gateway "
                         "requires terms and you haven't accepted them with `wallet pay`)")
    p_proxy.set_defaults(func=cmd_proxy)

    p_disp = sub.add_parser("dispute", help="Have an audit panel re-judge an answer saved with pay --save")
    _add_wallet_path(p_disp)
    p_disp.add_argument("record", help="File written by `pay --save`")
    p_disp.add_argument("--label", default="default", help="Account that receives half of any slash")
    p_disp.add_argument("--gateway", help="Gateway URL (default: the one the job went through)")
    p_disp.add_argument("--chain", help="Chain URL (default $CHAIN_URL or <gateway>/chain)")
    p_disp.set_defaults(func=cmd_dispute)

    for name, text in (("bond", "Lock coins as a validator deposit"),
                       ("unbond", "Start withdrawing a validator deposit (returns after the waiting period)")):
        p_bond = sub.add_parser(name, help=text + "; without --coins, show the deposit")
        _add_wallet_path(p_bond)
        p_bond.add_argument("--label", default="default")
        p_bond.add_argument("--coins", type=float, help="Amount in coins")
        p_bond.add_argument("--fee-atoms", type=int, default=DEFAULT_FEE_ATOMS, dest="fee_atoms")
        p_bond.add_argument("--chain", help="Chain node base URL")
        p_bond.set_defaults(func=cmd_bond)

    p_auth = sub.add_parser("authorize-miner", help="Authorise a miner's node key to mine for this address")
    _add_wallet_path(p_auth)
    p_auth.add_argument("--label", default="default")
    p_auth.add_argument("--node-key", required=True, dest="node_key",
                        help="The miner's node key (3,904 hex; it is in the miner's node.json as node_id)")
    p_auth.set_defaults(func=cmd_authorize_miner)

    p_seal = sub.add_parser("authorize-sealer", help="Authorise a sealing node's key to seal blocks for this address")
    _add_wallet_path(p_seal)
    p_seal.add_argument("--label", default="default")
    p_seal.add_argument("--sealer-key", required=True, dest="sealer_key",
                        help="The sealing node's public key (3,968 hex; the node prints it at start)")
    p_seal.set_defaults(func=cmd_authorize_sealer)

    p_hist = sub.add_parser("history", help="Show transfer history")
    _add_wallet_path(p_hist)
    p_hist.add_argument("--label", default="default")
    p_hist.add_argument("--address")
    p_hist.add_argument("--chain")
    p_hist.add_argument("--limit", type=int, default=20)
    p_hist.set_defaults(func=cmd_history)

    p_enc = sub.add_parser("encrypt", help="Encrypt a wallet file or node key with a passphrase "
                           "(or change the passphrase)")
    _add_wallet_path(p_enc)
    p_enc.add_argument("--file", help="Any key file (wallet.json, node.json, gateway_key.json); "
                       "default: the wallet")
    p_enc.add_argument("--new-passphrase-file", help="Read the new passphrase from this file instead of a prompt")
    p_enc.set_defaults(func=cmd_encrypt)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
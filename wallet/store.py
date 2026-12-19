"""Local wallet file store. Protect this file: it holds the seed phrase and private keys.

The wallet file holds a BIP-39 seed phrase. Accounts are post-quantum
(Ed25519 + ML-DSA-65) keys derived from it at m/44'/<coin_type>'/<account>' (see
wallet/hd.py), so the 24 words alone restore every derived account. Keys
imported with `import_keypair` are kept as "imported": the seed phrase does
NOT restore those.

File version 4. Files from versions 1 and 2 hold Ed25519 keys, which the
chain no longer accepts. Version 3 files hold post-quantum keys from before
the two halves were derived side by side: their saved private keys no longer
give their saved public keys. All of them are refused with a message saying
so. Their seed phrase still works: `restore` it into a new file to get the
current accounts of the same paths.

The file can be encrypted with a passphrase (wallet/keyfile.py): it then
holds only the sealed content. On mainnet it must be.

A wallet belongs to one network (wallet/network.py). Opening it with a
different NETWORK is refused, so testnet keys never end up making mainnet
addresses or the other way round.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from wallet import bip39, hd, keyfile, network
from wallet.address import is_valid_address, pubkey_to_address
from wallet.keys import KEY_ALGO, Keypair, is_public_key_hex

FILE_VERSION = 4


class WalletError(ValueError):
    pass


@dataclass
class WalletAccount:
    label: str
    address: str
    public_key_hex: str
    private_key_hex: str
    created_at: float
    path: str = ""  # derivation path; "" = imported key (not restorable from the seed)


class WalletStore:
    def __init__(self, path: str | Path = "data/wallet.json", *, prompt: bool = True,
                 passphrase: str | None = None, content: dict | None = None) -> None:
        """`passphrase` opens a sealed file without asking. `content`: the file's
        JSON already in hand (picked in a browser); `path` then only names it."""
        self.path = Path(path)
        self._prompt = prompt
        self._passphrase = passphrase
        self._content = content
        self._sealer: keyfile.Sealer | None = None
        self._sealer_ready = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.accounts: list[WalletAccount] = []
        self.mnemonic: str | None = None
        self.network = network.current()
        self._load()

    # ------------------------------------------------------------ file

    def _load(self) -> None:
        if self._content is None and not self.path.exists():
            return
        raw, self._sealer = keyfile.read_json(self.path, prompt=self._prompt, passphrase=self._passphrase,
                                              raw=self._content)
        self._sealer_ready = True
        saved_net = raw.get("network")
        if saved_net is not None and saved_net != self.network.name:
            # testnet and regtest share keys and prefix, so treat them as one.
            if network.NETWORKS.get(saved_net, self.network).hrp != self.network.hrp:
                raise WalletError(
                    f"{self.path} is a {saved_net} wallet but NETWORK={self.network.name}; "
                    f"set NETWORK={saved_net} or use another wallet file"
                )
        accounts = [WalletAccount(**a) for a in raw.get("accounts", [])]
        version = int(raw.get("version", 1))
        if version < FILE_VERSION and accounts:
            why = (
                f"is an old wallet file with Ed25519 keys. Haruhi now uses post-quantum "
                f"({KEY_ALGO}) keys and addresses, and the old ones are not valid any more."
                if version < 3
                else "was made before the two halves of a key were derived side by side "
                "(haruhi-wallet 0.2.0), so its saved keys no longer match its addresses."
            )
            raise WalletError(
                f"{self.path} {why} "
                "Create a new wallet file"
                + (", or `restore` this file's seed phrase into one." if raw.get("mnemonic") else ".")
            )
        self.mnemonic = raw.get("mnemonic")
        self.accounts = accounts

    def save(self) -> None:
        payload = {
            "coin": "haruhi",
            "version": FILE_VERSION,
            "network": self.network.name,
            "mnemonic": self.mnemonic,
            "accounts": [asdict(a) for a in self.accounts],
        }
        if not self._sealer_ready:  # a new file: seal it if a passphrase is available
            self._sealer = keyfile.sealer_for(self.path, sealed_on_disk=False, prompt=self._prompt)
            self._sealer_ready = True
        if self._sealer is None:
            payload["warning"] = "Seed phrase and private keys in plaintext. Anyone with this file can spend the coins."
        keyfile.write_json(self.path, payload, self._sealer)

    def encrypt(self, passphrase: str) -> None:
        """Seal this file with `passphrase` (or change the passphrase of a sealed one)."""
        self._sealer = keyfile.Sealer(passphrase)
        self._sealer_ready = True
        self.save()

    @property
    def encrypted(self) -> bool:
        return self._sealer is not None

    # ------------------------------------------------------------ seed

    def has_seed(self) -> bool:
        return bool(self.mnemonic)

    def init_seed(self, mnemonic: str | None = None, words: int = 24) -> str:
        """Give the wallet a seed phrase (new, or restored from `mnemonic`). Returns it."""
        if self.mnemonic:
            raise WalletError("wallet already has a seed phrase")
        if mnemonic is None:
            mnemonic = bip39.generate_mnemonic(words)
        else:
            bip39.mnemonic_to_entropy(mnemonic)  # raises on a typo or bad checksum
            mnemonic = bip39.normalize(mnemonic)
        self.mnemonic = mnemonic
        self.save()
        return mnemonic

    def _seed(self) -> bytes:
        if not self.mnemonic:
            raise WalletError("wallet has no seed phrase")
        return bip39.mnemonic_to_seed(self.mnemonic)

    def _next_account_index(self) -> int:
        prefix = f"m/44'/{self.network.coin_type}'/"
        used = [int(a.path[len(prefix):].rstrip("'")) for a in self.accounts if a.path.startswith(prefix)]
        return max(used, default=-1) + 1

    # ------------------------------------------------------------ accounts

    def _add(self, label: str, keypair: Keypair, path: str) -> WalletAccount:
        if any(a.label == label for a in self.accounts):
            raise ValueError(f"label already exists: {label}")
        if not is_public_key_hex(keypair.public_key_hex):
            raise WalletError(f"wallet accounts must be {KEY_ALGO} keys")
        acct = WalletAccount(
            label=label,
            address=pubkey_to_address(keypair.public_key_hex),
            public_key_hex=keypair.public_key_hex,
            private_key_hex=keypair.private_key_hex,
            created_at=time.time(),
            path=path,
        )
        self.accounts.append(acct)
        self.save()
        return acct

    def create(self, label: str = "default") -> WalletAccount:
        """Derive the next account from the seed. Makes a seed phrase first if there is none."""
        if any(a.label == label for a in self.accounts):
            raise ValueError(f"label already exists: {label}")
        if not self.mnemonic:
            self.init_seed()
        path = hd.account_path(self.network.coin_type, self._next_account_index())
        return self._add(label, hd.derive_keypair(self._seed(), path), path)

    def restore(self, mnemonic: str, accounts: int = 1) -> list[WalletAccount]:
        """Restore from a seed phrase into an empty wallet: derives accounts 0..accounts-1."""
        if self.mnemonic or self.accounts:
            raise WalletError(f"{self.path} is not empty; restore into a new wallet file")
        if accounts < 1:
            raise WalletError("accounts must be >= 1")
        self.init_seed(mnemonic)
        seed = self._seed()
        out = []
        for i in range(accounts):
            path = hd.account_path(self.network.coin_type, i)
            out.append(self._add("default" if i == 0 else f"account-{i}", hd.derive_keypair(seed, path), path))
        return out

    def import_keypair(self, label: str, keypair: Keypair) -> WalletAccount:
        return self._add(label, keypair, path="")

    def get(self, label: str | None = None, address: str | None = None) -> WalletAccount:
        if label:
            for a in self.accounts:
                if a.label == label:
                    return a
            raise KeyError(label)
        if address:
            if not is_valid_address(address):
                raise ValueError(f"invalid address: {address}")
            for a in self.accounts:
                if a.address == address:
                    return a
            raise KeyError(address)
        if not self.accounts:
            raise KeyError("wallet empty")
        return self.accounts[0]

    def keypair(self, label: str = "default") -> Keypair:
        acct = self.get(label=label)
        return Keypair(acct.private_key_hex, acct.public_key_hex)

    def list_addresses(self) -> list[str]:
        return [a.address for a in self.accounts]

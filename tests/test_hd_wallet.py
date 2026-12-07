"""Seed phrases (BIP-39), key derivation (SLIP-0010, then Ed25519 + ML-DSA-65), networks, wallet store."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from wallet import bip39, hd, network
from wallet.address import is_valid_address, pubkey_to_address
from wallet.keys import Keypair, generate_keypair
from wallet.store import WalletError, WalletStore

ABANDON_12 = " ".join(["abandon"] * 11 + ["about"])
# A key as the first testnet's wallets made them: 32-byte seed, 32-byte Ed25519 public key.
OLD_ED25519 = Keypair("00" * 32, "3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29")


class Bip39Tests(unittest.TestCase):
    def test_official_vector(self) -> None:
        # bip-0039 test vectors (trezor/python-mnemonic vectors.json), passphrase "TREZOR".
        self.assertEqual(bip39.entropy_to_mnemonic(bytes(16)), ABANDON_12)
        self.assertEqual(
            bip39.mnemonic_to_seed(ABANDON_12, "TREZOR").hex(),
            "c55257c360c07c72029aebc1b53c05ed0362ada38ead3e3e9efa3708e5349553"
            "1f09a6987599d18264c1e1c92f2cf141630c7a3c4ab7c81b2f001698e7463b04",
        )
        self.assertEqual(
            bip39.entropy_to_mnemonic(bytes.fromhex("7f" * 16)),
            "legal winner thank year wave sausage worth useful legal winner thank yellow",
        )

    def test_roundtrip_and_checksum(self) -> None:
        phrase = bip39.generate_mnemonic(24)
        self.assertEqual(len(phrase.split()), 24)
        self.assertEqual(len(bip39.mnemonic_to_entropy(phrase)), 32)
        with self.assertRaises(bip39.MnemonicError):
            bip39.mnemonic_to_entropy(" ".join(["abandon"] * 12))  # bad checksum
        with self.assertRaises(bip39.MnemonicError):
            bip39.mnemonic_to_entropy(ABANDON_12.replace("about", "aboot"))


class Slip10Tests(unittest.TestCase):
    def test_official_vector_1(self) -> None:
        # SLIP-0010 test vector 1 for ed25519.
        seed = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        key, chain = hd.master_key(seed)
        self.assertEqual(chain.hex(), "90046a93de5380a72b5e45010748567d5ea02bbf6522f979e05c0d8d8ca9fffb")
        self.assertEqual(key.hex(), "2b4be7f19ee27bbf30c667b642d5f4aa69fd169872f8fc3059c08ebae2eb19e7")
        self.assertEqual(
            hd.derive_private_key(seed, "m/0'").hex(),
            "68e0fe46dfb67e368c75379acec591dad19df3cde26e63b93a8e704f1dade7a3",
        )

    def test_hardened_only(self) -> None:
        with self.assertRaises(ValueError):
            hd.parse_path("m/44'/1031'/0")

    def test_account_key_is_hybrid_and_not_the_slip10_ed25519_key(self) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        seed = bip39.mnemonic_to_seed(ABANDON_12)
        path = hd.account_path(1031, 0)
        kp = hd.derive_keypair(seed, path)
        self.assertEqual(len(kp.public_key), 32 + 1952)
        self.assertEqual(kp.private_key, hd.key_seed(seed, path))
        self.assertEqual(kp.private_key, hd.derive_private_key(seed, path))
        # The Ed25519 half is not the key other SLIP-0010 software makes from the same path.
        plain = Ed25519PrivateKey.from_private_bytes(kp.private_key).public_key().public_bytes_raw()
        self.assertNotEqual(kp.public_key[:32], plain)
        self.assertEqual(hd.derive_keypair(seed, path), kp)  # same words, same key

    def test_halves_come_from_the_seed_side_by_side(self) -> None:
        # Each half's seed is its own tagged hash of the key seed; neither comes from the other.
        import hashlib

        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PrivateKey

        seed = bytes(range(32))
        pub = generate_keypair(seed).public_key
        ed = hashlib.sha256(b"haruhi-ed25519-v1|" + seed).digest()
        ml = hashlib.sha256(b"haruhi-ml-dsa-65-v1|" + seed).digest()
        self.assertEqual(pub[:32], Ed25519PrivateKey.from_private_bytes(ed).public_key().public_bytes_raw())
        self.assertEqual(pub[32:], MLDSA65PrivateKey.from_seed_bytes(ml).public_key().public_bytes_raw())

    def test_coin_types_differ(self) -> None:
        seed = bip39.mnemonic_to_seed(ABANDON_12)
        main = hd.derive_private_key(seed, hd.account_path(1031, 0))
        test = hd.derive_private_key(seed, hd.account_path(1, 0))
        self.assertNotEqual(main, test)


class NetworkTests(unittest.TestCase):
    def test_prefix_per_network(self) -> None:
        pub = generate_keypair(bytes(32)).public_key_hex
        with mock.patch.dict(os.environ, {"NETWORK": "mainnet"}):
            main_addr = pubkey_to_address(pub)
            self.assertTrue(main_addr.startswith("haruhi1"))
            self.assertTrue(is_valid_address(main_addr))
        with mock.patch.dict(os.environ, {"NETWORK": "testnet"}):
            test_addr = pubkey_to_address(pub)
            self.assertTrue(test_addr.startswith("testhrh1"))
            self.assertTrue(is_valid_address(test_addr))
            self.assertFalse(is_valid_address(main_addr))  # wrong network is rejected
            self.assertTrue(network.looks_like_address(main_addr))

    def test_unknown_network(self) -> None:
        with mock.patch.dict(os.environ, {"NETWORK": "mainnett"}):
            with self.assertRaises(ValueError):
                network.current()


class StoreV2Tests(unittest.TestCase):
    def test_create_uses_seed_and_restore_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WalletStore(Path(tmp) / "a.json")
            first = store.create("default")
            second = store.create("miner")
            self.assertEqual(first.path, "m/44'/1'/0'")
            self.assertEqual(second.path, "m/44'/1'/1'")
            restored = WalletStore(Path(tmp) / "b.json").restore(store.mnemonic, accounts=2)
            self.assertEqual([a.address for a in restored], [first.address, second.address])
            self.assertEqual(restored[1].private_key_hex, second.private_key_hex)

    def test_restore_refuses_non_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WalletStore(Path(tmp) / "a.json")
            store.create()
            with self.assertRaises(WalletError):
                store.restore(ABANDON_12)

    def test_network_mismatch_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.json"
            with mock.patch.dict(os.environ, {"NETWORK": "testnet"}):
                WalletStore(p).create()
            with mock.patch.dict(os.environ, {"NETWORK": "regtest"}):
                WalletStore(p)  # same prefix and keys: allowed
            with mock.patch.dict(os.environ, {"NETWORK": "mainnet"}):
                with self.assertRaises(WalletError):
                    WalletStore(p)

    def test_accounts_are_post_quantum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = WalletStore(Path(tmp) / "a.json")
            acct = store.create()
            self.assertEqual(len(store.keypair().public_key), 32 + 1952)
            self.assertTrue(acct.address.startswith("testhrh1p"))
            self.assertEqual(json.loads(store.path.read_text(encoding="utf-8"))["version"], 4)
            with self.assertRaises(WalletError):
                store.import_keypair("old", OLD_ED25519)

    def test_old_ed25519_file_is_refused(self) -> None:
        kp = OLD_ED25519
        account = {"label": "old", "address": pubkey_to_address(kp.public_key_hex),
                   "public_key_hex": kp.public_key_hex, "private_key_hex": kp.private_key_hex,
                   "created_at": 0.0}
        with tempfile.TemporaryDirectory() as tmp:
            v1 = Path(tmp) / "v1.json"
            v1.write_text(json.dumps({"coin": "haruhi", "accounts": [account]}), encoding="utf-8")
            with self.assertRaises(WalletError):
                WalletStore(v1)
            v2 = Path(tmp) / "v2.json"
            v2.write_text(json.dumps({"coin": "haruhi", "version": 2, "network": "regtest",
                                      "mnemonic": ABANDON_12, "accounts": [dict(account, path="m/44'/1'/0'")]}),
                          encoding="utf-8")
            with self.assertRaisesRegex(WalletError, "restore"):
                WalletStore(v2)
            # Version 3: post-quantum keys from the old derivation, refused too.
            v3 = Path(tmp) / "v3.json"
            v3.write_text(json.dumps({"coin": "haruhi", "version": 3, "network": "regtest",
                                      "mnemonic": ABANDON_12, "accounts": [dict(account, path="m/44'/1'/0'")]}),
                          encoding="utf-8")
            with self.assertRaisesRegex(WalletError, "side by side.*restore"):
                WalletStore(v3)
            # The old seed phrase still works: it restores the post-quantum account of the same path.
            restored = WalletStore(Path(tmp) / "new.json").restore(ABANDON_12)
            self.assertEqual(restored[0].path, "m/44'/1'/0'")
            self.assertTrue(is_valid_address(restored[0].address))


if __name__ == "__main__":
    unittest.main()

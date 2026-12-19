"""Encrypted key files (wallet/keyfile.py): wallets and node keys at rest."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from shard.transport import NodeIdentity
from wallet import keyfile, private_file
from wallet.store import WalletStore


def assert_owner_only(test: unittest.TestCase, path: Path) -> None:
    """Only the owner can read path: mode 0600, or on Windows an access list of just this user and SYSTEM."""
    if sys.platform != "win32":
        test.assertEqual(oct(path.stat().st_mode & 0o777), "0o600")
        return
    sddl = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"(Get-Acl -LiteralPath '{path}').Sddl"],
        capture_output=True, text=True, check=True).stdout.strip()
    sid = private_file.current_user_sid()
    flags, aces = re.fullmatch(r".*D:([A-Z]*)((?:\([^)]*\))*)", sddl).groups()
    test.assertIn("P", flags, sddl)  # protected: nothing inherited from the folder
    test.assertEqual(sorted(re.findall(r"\(([^)]*)\)", aces)), sorted([f"A;;FA;;;{sid}", "A;;FA;;;SY"]), sddl)


FAST = mock.patch.object(keyfile, "SCRYPT_N", 2**14)  # tests only: the minimum the reader accepts


class KeyfileTests(unittest.TestCase):
    def setUp(self) -> None:
        FAST.start()
        self.addCleanup(FAST.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.pw = self.dir / "pass"
        self.pw.write_text("correct horse battery\n")
        env = {"NETWORK": "testnet"}
        env.pop(keyfile.ENV_FILE, None)
        self.env = mock.patch.dict(os.environ, env)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop(keyfile.ENV_FILE, None)

    def _with_pass(self, path: Path | None = None):
        return mock.patch.dict(os.environ, {keyfile.ENV_FILE: str(path or self.pw)})

    def test_wallet_sealed_with_passphrase_and_reopens(self) -> None:
        w = self.dir / "w.json"
        with self._with_pass():
            store = WalletStore(w, prompt=False)
            acct = store.create("miner")
            self.assertTrue(store.encrypted)
        text = w.read_text()
        self.assertNotIn(acct.private_key_hex, text)
        self.assertNotIn(store.mnemonic.split()[0] + " ", text)
        self.assertTrue(keyfile.is_sealed(json.loads(text)))
        assert_owner_only(self, w)
        with self._with_pass():
            again = WalletStore(w, prompt=False)
        self.assertEqual(again.keypair("miner").private_key_hex, acct.private_key_hex)
        self.assertEqual(again.mnemonic, store.mnemonic)

    def test_private_file_locks_down_an_existing_readable_file(self) -> None:
        f = self.dir / "token"
        f.write_text("old")
        if sys.platform != "win32":
            os.chmod(f, 0o644)
        with os.fdopen(private_file.create(f), "w") as fh:
            fh.write("secret")
        self.assertEqual(f.read_text(), "secret")
        assert_owner_only(self, f)

    def test_sealed_wallet_needs_the_passphrase(self) -> None:
        w = self.dir / "w.json"
        with self._with_pass():
            WalletStore(w, prompt=False).create("a")
        with self.assertRaisesRegex(keyfile.KeyfileError, "is encrypted"):
            WalletStore(w, prompt=False)
        wrong = self.dir / "wrong"
        wrong.write_text("not the passphrase")
        with self._with_pass(wrong), self.assertRaisesRegex(keyfile.KeyfileError, "wrong passphrase"):
            WalletStore(w, prompt=False)

    def test_tampered_parameters_fail_to_open(self) -> None:
        w = self.dir / "w.json"
        with self._with_pass():
            WalletStore(w, prompt=False).create("a")
        raw = json.loads(w.read_text())
        raw["salt"] = "00" * 16
        w.write_text(json.dumps(raw))
        with self._with_pass(), self.assertRaises(keyfile.KeyfileError):
            WalletStore(w, prompt=False)

    def test_plaintext_testnet_wallet_is_sealed_on_next_save(self) -> None:
        w = self.dir / "w.json"
        store = WalletStore(w, prompt=False)
        store.create("a")
        self.assertFalse(keyfile.is_sealed(json.loads(w.read_text())))
        self.assertIn("plaintext", w.read_text())
        with self._with_pass():
            store = WalletStore(w, prompt=False)
            store.create("b")
        self.assertTrue(keyfile.is_sealed(json.loads(w.read_text())))

    def test_mainnet_refuses_plaintext_keys(self) -> None:
        with mock.patch.dict(os.environ, {"NETWORK": "mainnet"}):
            with self.assertRaisesRegex(keyfile.KeyfileError, "mainnet keys must be encrypted"):
                WalletStore(self.dir / "m.json", prompt=False).create("a")
            with self.assertRaisesRegex(keyfile.KeyfileError, "mainnet keys must be encrypted"):
                NodeIdentity.load_or_create(self.dir / "node.json")
            with self._with_pass():
                WalletStore(self.dir / "m.json", prompt=False).create("a")
                NodeIdentity.load_or_create(self.dir / "node.json")

    def test_node_key_sealed_and_stable(self) -> None:
        p = self.dir / "node.json"
        plain_id = NodeIdentity.load_or_create(p).node_id  # testnet, no passphrase: plaintext
        self.assertIn("seed", json.loads(p.read_text()))
        with self._with_pass():
            self.assertEqual(NodeIdentity.load_or_create(p).node_id, plain_id)  # sealed now
            self.assertTrue(keyfile.is_sealed(json.loads(p.read_text())))
            self.assertEqual(NodeIdentity.load_or_create(p).node_id, plain_id)
        with self.assertRaisesRegex(keyfile.KeyfileError, "is encrypted"):
            NodeIdentity.load_or_create(p)

    def test_encrypt_command_changes_passphrase(self) -> None:
        from wallet import cli

        w = self.dir / "w.json"
        WalletStore(w, prompt=False).create("a")
        new = self.dir / "new"
        new.write_text("another long passphrase")
        cli.main(["encrypt", "--wallet", str(w), "--new-passphrase-file", str(new)])
        with self._with_pass(new):
            self.assertEqual(len(WalletStore(w, prompt=False).accounts), 1)
        newer = self.dir / "newer"
        newer.write_text("third long passphrase")
        with self._with_pass(new):
            cli.main(["encrypt", "--file", str(w), "--new-passphrase-file", str(newer)])
        with self._with_pass(newer):
            self.assertEqual(len(WalletStore(w, prompt=False).accounts), 1)

    def test_short_passphrase_refused(self) -> None:
        with self.assertRaises(keyfile.KeyfileError):
            keyfile.Sealer("short")


if __name__ == "__main__":
    unittest.main()

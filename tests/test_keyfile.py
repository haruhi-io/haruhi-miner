"""Encrypted node keys and the `python -m wallet encrypt` command.

Wallet-file encryption itself is tested in haruhi-wallet (tests/test_keyfile.py)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from shard.transport import NodeIdentity
from haruhi_wallet import keyfile
from haruhi_wallet.store import WalletStore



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



if __name__ == "__main__":
    unittest.main()

"""Original network magic / peer hello — reject foreign coins."""

from __future__ import annotations

import unittest

from chain.p2p import NETWORK_MAGIC, PeerBook


class P2PTests(unittest.TestCase):
    def test_accepts_same_magic(self) -> None:
        book = PeerBook(self_id="node-a")
        msg = book.hello_payload(1, "ab" * 32)
        msg["peer_id"] = "node-b"
        peer = book.accept_hello(msg, "http://127.0.0.1:8333")
        self.assertEqual(peer.peer_id, "node-b")
        self.assertEqual(len(book.peers), 1)

    def test_rejects_foreign_magic(self) -> None:
        book = PeerBook(self_id="node-a")
        msg = book.hello_payload(1, "ab" * 32)
        msg["peer_id"] = "node-b"
        msg["magic"] = "f9beb4d9"  # Bitcoin mainnet magic — must not mix
        with self.assertRaises(ValueError):
            book.accept_hello(msg, "http://evil")

    def test_magic_is_ours(self) -> None:
        self.assertEqual(NETWORK_MAGIC.hex(), "c0a1f017")
        self.assertNotEqual(NETWORK_MAGIC.hex(), "f9beb4d9")
        self.assertNotEqual(NETWORK_MAGIC.hex(), "fbc0b6db")  # Litecoin-ish


if __name__ == "__main__":
    unittest.main()
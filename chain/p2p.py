"""Minimal original P2P identity — not compatible with BTC/LTC networks."""

from __future__ import annotations

import ipaddress
import os
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit


# Unique to this coin (not Bitcoin/Litecoin magic)
NETWORK_MAGIC = bytes.fromhex(os.getenv("POUW_MAGIC", "c0a1f017"))
PROTOCOL_VERSION = 1
USER_AGENT = os.getenv("POUW_USER_AGENT", "/Haruhi:0.1.0/")
P2P_PORT = int(os.getenv("P2P_PORT", "17170"))


@dataclass
class PeerInfo:
    url: str
    peer_id: str
    height: int = 0
    user_agent: str = USER_AGENT
    last_seen: float = field(default_factory=time.time)
    # Who opened the connection: True = they dialed us, False = we dialed them.
    inbound: bool = True
    # Can this peer accept connections? None = not checked yet.
    reachable: bool | None = None
    scope: str = ""  # "public" | "local" (LAN/loopback): where the open port was seen
    checked_at: float = 0.0

    def touch(self, height: int | None = None) -> None:
        self.last_seen = time.time()
        if height is not None:
            self.height = height


def address_scope(host: str) -> str:
    """'local' for loopback/LAN/link-local addresses, 'public' otherwise."""
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return "public"  # a hostname; assume it resolves publicly
    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return "local"
    return "public"


def dialback_url(client_host: str, advertised_url: str, default_port: int = 8332) -> str:
    """Where to test a peer's open port: the IP it connected FROM, at the port
    it says it listens on. Never the host it claims, so a hello cannot make
    us probe a third party."""
    try:
        port = urlsplit(advertised_url).port if advertised_url else None
    except ValueError:
        port = None
    port = port or default_port
    host = f"[{client_host}]" if ":" in client_host else client_host
    return f"http://{host}:{port}"


@dataclass
class PeerBook:
    self_id: str
    peers: dict[str, PeerInfo] = field(default_factory=dict)
    # What other nodes found when they tried to connect back to us.
    self_reachable: bool | None = None
    self_seen_as: str = ""
    self_checked_by: str = ""
    self_checked_at: float = 0.0

    def mark_reachability(self, peer_id: str, reachable: bool, url: str = "") -> None:
        p = self.peers.get(peer_id)
        if p is None:
            return
        p.reachable = reachable
        p.checked_at = time.time()
        if url:
            p.scope = address_scope(urlsplit(url).hostname or "")
            if reachable:
                p.url = url  # an address that is known to answer

    def note_self_reachability(self, report: dict[str, Any], reporter: str) -> None:
        """Record what a peer saw when it dialed back to us."""
        if not isinstance(report, dict) or "reachable" not in report:
            return
        self.self_reachable = bool(report["reachable"])
        self.self_seen_as = str(report.get("seen_as") or "")
        self.self_checked_by = reporter
        self.self_checked_at = time.time()

    def self_status(self) -> dict[str, Any]:
        host = urlsplit(self.self_seen_as).hostname or "" if self.self_seen_as else ""
        return {
            "reachable": self.self_reachable,
            "seen_as": self.self_seen_as,
            "scope": address_scope(host) if host else "",
            "checked_by": self.self_checked_by,
            "checked_at": self.self_checked_at,
        }

    def hello_payload(self, height: int, best_hash: str) -> dict[str, Any]:
        return {
            "magic": NETWORK_MAGIC.hex(),
            "protocol_version": PROTOCOL_VERSION,
            "user_agent": USER_AGENT,
            "peer_id": self.self_id,
            "p2p_port": P2P_PORT,
            "height": height,
            "best_hash": best_hash,
            "time": int(time.time()),
        }

    def accept_hello(self, msg: dict[str, Any], peer_url: str, inbound: bool = True) -> PeerInfo:
        if msg.get("magic") != NETWORK_MAGIC.hex():
            raise ValueError("foreign network magic — not this coin")
        if int(msg.get("protocol_version", -1)) != PROTOCOL_VERSION:
            raise ValueError("unsupported protocol version")
        peer_id = str(msg.get("peer_id") or "")
        if not peer_id or peer_id == self.self_id:
            raise ValueError("invalid peer_id")
        info = PeerInfo(
            url=peer_url,
            peer_id=peer_id,
            height=int(msg.get("height") or 0),
            user_agent=str(msg.get("user_agent") or USER_AGENT),
            inbound=inbound,
        )
        prev = self.peers.get(peer_id)
        if prev is not None and prev.reachable is not None:
            # Keep the last check until a new one replaces it.
            info.reachable, info.scope, info.checked_at = prev.reachable, prev.scope, prev.checked_at
            if prev.reachable:
                info.url = prev.url
        self.peers[peer_id] = info
        return info

    def list_peers(self) -> list[dict[str, Any]]:
        return [
            {
                "peer_id": p.peer_id,
                "url": p.url,
                "height": p.height,
                "user_agent": p.user_agent,
                "last_seen": p.last_seen,
                "inbound": p.inbound,
                "reachable": p.reachable,
                "scope": p.scope,
                "checked_at": p.checked_at,
            }
            for p in self.peers.values()
        ]
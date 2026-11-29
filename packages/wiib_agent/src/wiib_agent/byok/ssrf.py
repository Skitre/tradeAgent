"""SSRF protection for BYOK LLM endpoint base URLs (BaseUrlGuard)."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Sequence
from urllib.parse import urljoin, urlparse

from wiib_common.config import Settings
from wiib_common.i18n import MessageCatalog, get_message_catalog

IPAddr = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNet = ipaddress.IPv4Network | ipaddress.IPv6Network
DnsResolver = Callable[[str], Sequence[str]]

# RFC 6598 Shared Address Space (CGNAT) — includes Alibaba Cloud metadata 100.100.100.200
_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_IPV4_UNSPECIFIED_NET = ipaddress.IPv4Network("0.0.0.0/8")
_IPV4_LOOPBACK_NET = ipaddress.IPv4Network("127.0.0.0/8")
_IPV4_LINK_LOCAL_NET = ipaddress.IPv4Network("169.254.0.0/16")
_IPV4_MULTICAST_NET = ipaddress.IPv4Network("224.0.0.0/4")
_IPV4_PRIVATE_NETS = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)

_IPV6_ULA_NET = ipaddress.IPv6Network("fc00::/7")
_IPV6_SITE_LOCAL_NET = ipaddress.IPv6Network("fec0::/10")
_IPV6_LINK_LOCAL_NET = ipaddress.IPv6Network("fe80::/10")
_IPV6_MULTICAST_NET = ipaddress.IPv6Network("ff00::/8")
_IPV6_NAT64_NET = ipaddress.IPv6Network("64:ff9b::/96")
_IPV6_6TO4_NET = ipaddress.IPv6Network("2002::/16")
_IPV6_SIIT_NET = ipaddress.IPv6Network("0:0:0:0:ffff:0:0:0/96")


def _default_dns_resolver(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    ips: list[str] = []
    seen: set[str] = set()
    for _family, _type, _proto, _canon, sockaddr in infos:
        ip_str = str(sockaddr[0])
        if "%" in ip_str:
            ip_str = ip_str.split("%", 1)[0]
        if ip_str not in seen:
            seen.add(ip_str)
            ips.append(ip_str)
    return ips


def _unwrap_embedded_v4(addr: IPAddr) -> ipaddress.IPv4Address | None:
    """Extract embedded IPv4 from mapped, compatible, NAT64, 6to4, SIIT, or Teredo IPv6 addresses."""
    if not isinstance(addr, ipaddress.IPv6Address):
        return None
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    if addr.sixtofour is not None:
        return addr.sixtofour
    if addr.teredo is not None:
        return addr.teredo[1]
    raw = addr.packed
    if addr in _IPV6_NAT64_NET:
        return ipaddress.IPv4Address(raw[12:16])
    if addr in _IPV6_SIIT_NET:
        return ipaddress.IPv4Address(raw[12:16])
    # IPv4-compatible ::a.b.c.d (first 12 bytes zero, excluding :: and ::1 which are already blocked)
    if raw[:12] == b"\x00" * 12 and raw[12:16] not in (b"\x00\x00\x00\x00", b"\x00\x00\x00\x01"):
        return ipaddress.IPv4Address(raw[12:16])
    return None


def _is_blocked_addr(addr: IPAddr) -> bool:
    if isinstance(addr, ipaddress.IPv4Address):
        return (
            addr in _IPV4_LOOPBACK_NET
            or addr in _IPV4_UNSPECIFIED_NET
            or addr in _IPV4_LINK_LOCAL_NET
            or addr in _IPV4_MULTICAST_NET
            or addr in _CGNAT_NET
            or any(addr in net for net in _IPV4_PRIVATE_NETS)
            or addr.is_reserved
            or addr.is_private
        )

    # IPv6 native checks
    return (
        addr.is_loopback
        or addr.is_unspecified
        or addr in _IPV6_LINK_LOCAL_NET
        or addr in _IPV6_MULTICAST_NET
        or addr in _IPV6_ULA_NET
        or addr in _IPV6_SITE_LOCAL_NET
    )


def _effective_port(scheme: str, port: int | None) -> int:
    if port is not None:
        return port
    return 443 if scheme.lower() == "https" else 80


class BaseUrlGuard:
    """SSRF firewall validating user-supplied BYOK base URLs and redirects.

    Always enforces `http`/`https` scheme, non-empty host, no `user:pass@` userinfo,
    valid port, and no cross-host redirects.

    - `block_private=False` (local-first default): permits `localhost`, loopback (`127.0.0.1`,
      `::1`), and RFC1918 LAN hosts so local LLMs (Ollama, vLLM, LM Studio, local proxies)
      work out of the box without configuring an allowlist.
    - `block_private=True` (opt-in via `WIIB_TRADER_SSRF_BLOCK_PRIVATE=true`): blocks
      loopback, RFC1918 private, link-local, CGNAT (`100.64.0.0/10`), multicast, and
      IPv6-embedded IPv4 addresses unless explicitly matched by `WIIB_TRADER_BASEURL_ALLOWLIST`.
    """

    def __init__(
        self,
        allowlist: str | Sequence[str] = "",
        *,
        block_private: bool = False,
        messages: MessageCatalog | None = None,
        resolver: DnsResolver | None = None,
    ) -> None:
        self._block_private = bool(block_private)
        self._messages = messages or get_message_catalog()
        self._resolver: DnsResolver = resolver or _default_dns_resolver
        self._allowed_hosts: set[str] = set()
        self._allowed_nets: list[IPNet] = []

        items: Sequence[str] = (
            [s.strip() for s in allowlist.split(",") if s.strip()]
            if isinstance(allowlist, str)
            else [s.strip() for s in allowlist if s and s.strip()]
        )
        for item in items:
            if "/" in item:
                try:
                    self._allowed_nets.append(ipaddress.ip_network(item, strict=False))
                    continue
                except ValueError:
                    pass
            try:
                ip = ipaddress.ip_address(item)
                self._allowed_nets.append(ipaddress.ip_network(ip))
                self._allowed_hosts.add(item.lower())
            except ValueError:
                self._allowed_hosts.add(item.lower())

    @property
    def block_private(self) -> bool:
        return self._block_private

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        messages: MessageCatalog | None = None,
        resolver: DnsResolver | None = None,
    ) -> BaseUrlGuard:
        return cls(
            settings.wiib_trader_baseurl_allowlist,
            block_private=settings.wiib_trader_ssrf_block_private,
            messages=messages,
            resolver=resolver,
        )

    def _is_ip_allowlisted(self, addr: IPAddr) -> bool:
        for net in self._allowed_nets:
            if isinstance(addr, ipaddress.IPv4Address) and isinstance(net, ipaddress.IPv4Network) and addr in net:
                return True
            if isinstance(addr, ipaddress.IPv6Address) and isinstance(net, ipaddress.IPv6Network) and addr in net:
                return True
        return False

    def check(self, base_url: str | None) -> str | None:
        """Validate baseUrl; return localized error string on violation, or None if permitted."""
        if not base_url or not base_url.strip():
            return self._messages.get("agent.endpoint.baseUrl.malformed")
        raw = base_url.strip()
        try:
            parsed = urlparse(raw)
        except Exception:
            return self._messages.get("agent.endpoint.baseUrl.malformed")

        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            return self._messages.get("agent.endpoint.baseUrl.schemeUnsupported")

        # Reject userinfo (user:pass@host) to avoid credential confusion / SSRF parser differentials.
        if parsed.username is not None or parsed.password is not None:
            return self._messages.get("agent.endpoint.baseUrl.malformed")

        try:
            _ = parsed.port
        except ValueError:
            return self._messages.get("agent.endpoint.baseUrl.malformed")

        host = parsed.hostname
        if not host or not host.strip():
            return self._messages.get("agent.endpoint.baseUrl.hostMissing")

        if not self._block_private:
            return None

        host_lower = host.strip().lower()
        if host_lower in self._allowed_hosts:
            return None

        # Check direct IP literal before invoking DNS resolver.
        ips_to_check: list[IPAddr] = []
        try:
            ips_to_check.append(ipaddress.ip_address(host_lower))
        except ValueError:
            try:
                resolved = self._resolver(host_lower)
            except Exception:
                return self._messages.get("agent.endpoint.baseUrl.hostUnresolvable")
            if not resolved:
                return self._messages.get("agent.endpoint.baseUrl.hostUnresolvable")
            for ip_str in resolved:
                try:
                    ips_to_check.append(ipaddress.ip_address(ip_str))
                except ValueError:
                    return self._messages.get("agent.endpoint.baseUrl.hostUnresolvable")

        for addr in ips_to_check:
            if self._is_ip_allowlisted(addr):
                continue
            if _is_blocked_addr(addr):
                return self._messages.get("agent.endpoint.baseUrl.privateBlocked")
            embedded = _unwrap_embedded_v4(addr)
            if embedded is not None and not self._is_ip_allowlisted(embedded) and _is_blocked_addr(embedded):
                return self._messages.get("agent.endpoint.baseUrl.privateBlocked")
        return None

    def check_redirect(self, original_url: str, location: str) -> str | None:
        """Block cross-host redirects and validate any redirect target against SSRF rules."""
        resolved = urljoin(original_url, location)
        orig = urlparse(original_url.strip())
        target = urlparse(resolved.strip())
        if not orig.hostname or not target.hostname or orig.hostname.lower() != target.hostname.lower():
            return self._messages.get("agent.endpoint.baseUrl.privateBlocked")
        return self.check(resolved)

    @staticmethod
    def same_origin(saved: str | None, target: str | None) -> bool:
        """True iff normalized scheme, host, and port match (guards blank-key reuse on URL edits)."""
        if not saved or not target:
            return False
        try:
            a = urlparse(saved.strip())
            b = urlparse(target.strip())
            if not a.scheme or not b.scheme or not a.hostname or not b.hostname:
                return False
            if a.username is not None or a.password is not None or b.username is not None or b.password is not None:
                return False
            return (
                a.scheme.lower() == b.scheme.lower()
                and a.hostname.lower() == b.hostname.lower()
                and _effective_port(a.scheme, a.port) == _effective_port(b.scheme, b.port)
            )
        except ValueError:
            return False

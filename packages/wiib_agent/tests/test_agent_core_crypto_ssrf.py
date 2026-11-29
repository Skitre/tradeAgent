"""Tests for ApiKeyCrypto (AES-256-GCM) and BaseUrlGuard (SSRF matrix & allowlist)."""

from __future__ import annotations

import base64
import os

import pytest

from wiib_agent.byok.crypto import IV_LEN, TAG_LEN, ApiKeyCrypto
from wiib_agent.byok.ssrf import BaseUrlGuard
from wiib_common.config import Settings
from wiib_common.enums import AgentLang
from wiib_common.i18n import RequestLang


def _make_secret() -> str:
    return base64.b64encode(os.urandom(32)).decode("ascii")


# ==================== ApiKeyCrypto ====================


class TestApiKeyCrypto:
    def test_round_trip_and_unique_iv(self) -> None:
        crypto = ApiKeyCrypto(_make_secret())
        plain = "sk-proj-super-secret-api-key-9876"
        c1 = crypto.encrypt(plain)
        c2 = crypto.encrypt(plain)
        assert c1 != c2  # 12-byte random IV each call
        raw1 = base64.b64decode(c1)
        assert len(raw1) == IV_LEN + len(plain.encode("utf-8")) + TAG_LEN
        assert crypto.decrypt(c1) == plain
        assert crypto.decrypt(c2) == plain
        assert crypto.key_tail(c1) == "9876"

    def test_tamper_in_iv_ciphertext_and_tag_rejected(self) -> None:
        crypto = ApiKeyCrypto(_make_secret())
        enc = crypto.encrypt("sk-test-12345678")
        raw = bytearray(base64.b64decode(enc))

        for pos in (0, IV_LEN + 2, len(raw) - 1):
            tampered = bytearray(raw)
            tampered[pos] ^= 0x01
            tampered_b64 = base64.b64encode(bytes(tampered)).decode("ascii")
            with pytest.raises(RuntimeError, match="decryption failed"):
                crypto.decrypt(tampered_b64)
            assert crypto.key_tail(tampered_b64) == "????"

    def test_wrong_key_and_blank_secret(self) -> None:
        c1 = ApiKeyCrypto(_make_secret())
        c2 = ApiKeyCrypto(_make_secret())
        enc = c1.encrypt("sk-12345")
        with pytest.raises(RuntimeError, match="decryption failed"):
            c2.decrypt(enc)

        unconfigured = ApiKeyCrypto("")
        assert not unconfigured.configured
        with pytest.raises(RuntimeError, match="WIIB_TRADER_KEY_SECRET"):
            unconfigured.encrypt("abc")

        with pytest.raises(ValueError, match="32 bytes"):
            ApiKeyCrypto(base64.b64encode(b"short-key").decode("ascii"))

    def test_tail_short_keys(self) -> None:
        crypto = ApiKeyCrypto(_make_secret())
        assert crypto.key_tail(crypto.encrypt("abcd")) == "****"
        assert crypto.key_tail(crypto.encrypt("abcde")) == "bcde"

    def test_from_settings_dev_key_fallback(self) -> None:
        s1 = Settings(WIIB_TRADER_KEY_SECRET="")
        s2 = Settings(WIIB_TRADER_KEY_SECRET="")
        c1 = ApiKeyCrypto.from_settings(s1)
        c2 = ApiKeyCrypto.from_settings(s2)
        assert c1.configured is True
        enc = c1.encrypt("sk-local-ollama-test-9999")
        assert c2.decrypt(enc) == "sk-local-ollama-test-9999"
        assert c2.key_tail(enc) == "9999"


# ==================== BaseUrlGuard SSRF Matrix ====================


class TestBaseUrlGuard:
    @pytest.fixture(autouse=True)
    def _en_lang(self):
        tok = RequestLang.set(AgentLang.EN)
        try:
            yield
        finally:
            RequestLang.reset(tok)

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:11434",
            "http://127.0.0.1:11434/v1",
            "http://localhost:8000/v1",
            "http://[::1]:11434/v1",
            "http://192.168.1.10:8080/v1",
            "http://10.0.0.5:8080/v1",
            "http://172.16.0.10:8080/v1",
            "https://api.openai.com/v1",
        ],
    )
    def test_default_local_first_allows_localhost_and_lan(self, url: str) -> None:
        guard = BaseUrlGuard()
        assert guard.block_private is False
        assert guard.check(url) is None

    def test_default_local_first_still_rejects_bad_schemes_userinfo_and_cross_host_redirects(self) -> None:
        guard = BaseUrlGuard.from_settings(Settings())
        assert guard.block_private is False
        assert guard.check("file:///etc/passwd") is not None
        assert guard.check("ftp://127.0.0.1:11434") is not None
        assert guard.check("http://user:pass@127.0.0.1:11434") is not None
        assert guard.check("https://user:pass@api.openai.com") is not None
        assert guard.check("https://") is not None
        assert guard.check("") is not None
        assert guard.check_redirect("http://127.0.0.1:11434/v1", "http://evil.example/steal") is not None
        assert guard.check_redirect("http://127.0.0.1:11434/v1", "/v1/models") is None

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8080",
            "http://127.255.0.1/v1",
            "http://[::1]:8080/v1",
            "http://0.0.0.0/v1",
            "http://[::]/v1",
            "http://10.0.0.1/v1",
            "http://172.16.0.1/v1",
            "http://172.31.255.254/v1",
            "http://192.168.1.10/v1",
            "http://169.254.169.254/latest/meta-data/",
            "http://[fe80::1]/v1",
            "http://224.0.0.1/v1",
            "http://[ff02::1]/v1",
            "http://[fc00::1]/v1",
            "http://[fd12:3456:789a::1]/v1",
            # RFC 6598 CGNAT including Alibaba Cloud metadata 100.100.100.200
            "http://100.64.0.1/v1",
            "http://100.100.100.200/latest/meta-data/",
            "http://100.127.255.254/v1",
            # Embedded IPv4 in IPv6 variants
            "http://[::ffff:127.0.0.1]/v1",
            "http://[::ffff:169.254.169.254]/v1",
            "http://[::ffff:100.100.100.200]/v1",
            "http://[64:ff9b::169.254.169.254]/v1",
            "http://[64:ff9b::a9fe:a9fe]/v1",
            "http://[2002:0a00:0001::1]/v1",
            "http://[::ffff:0:127.0.0.1]/v1",
            "http://[::127.0.0.1]/v1",
        ],
    )
    def test_strict_mode_blocks_private_local_cgnat_and_embedded_v6(self, url: str) -> None:
        guard = BaseUrlGuard(block_private=True)
        err = guard.check(url)
        assert err is not None, f"Expected SSRF block for {url}"

    def test_strict_mode_blocks_localhost_dns_and_mixed_records(self) -> None:
        dns = {
            "localhost": ["127.0.0.1"],
            "rebind.example": ["1.1.1.1", "10.0.0.5"],
            "aliyun-meta.example": ["100.100.100.200"],
            "api.openai.com": ["104.18.7.192", "2606:4700::6812:7c0"],
        }
        guard = BaseUrlGuard(block_private=True, resolver=lambda host: dns[host])
        assert guard.check("http://localhost:8080") is not None
        assert guard.check("https://rebind.example/v1") is not None
        assert guard.check("https://aliyun-meta.example/v1") is not None
        assert guard.check("https://api.openai.com") is None
        assert guard.check("https://unresolvable.invalid") is not None

    def test_strict_mode_blocks_bad_schemes_userinfo_and_missing_host(self) -> None:
        guard = BaseUrlGuard(block_private=True, resolver=lambda _h: ["1.1.1.1"])
        assert guard.check("ftp://api.openai.com") is not None
        assert guard.check("file:///etc/passwd") is not None
        assert guard.check("https://user:pass@api.openai.com") is not None
        assert guard.check("https://") is not None
        assert guard.check("") is not None

    def test_strict_mode_allowlist_hosts_and_cidrs_and_from_settings(self) -> None:
        guard = BaseUrlGuard.from_settings(
            Settings(
                WIIB_TRADER_SSRF_BLOCK_PRIVATE=True,
                WIIB_TRADER_BASEURL_ALLOWLIST="host.docker.internal, 172.18.0.0/16",
            ),
            resolver=lambda h: ["172.18.0.42"] if h == "proxy.local" else ["10.0.0.5"],
        )
        assert guard.block_private is True
        # Hostname allowlist bypasses DNS
        assert guard.check("http://host.docker.internal:8317") is None
        # CIDR allowlist permits resolved IP inside CIDR
        assert guard.check("http://proxy.local:8317") is None
        # Non-allowlisted private IP still blocked
        assert guard.check("http://other.local:8317") is not None

    def test_same_origin_and_redirect_guard(self) -> None:
        assert BaseUrlGuard.same_origin("https://api.openai.com/v1", "https://api.openai.com:443/other")
        assert BaseUrlGuard.same_origin("http://example.com:80", "http://EXAMPLE.COM/")
        assert not BaseUrlGuard.same_origin("https://api.openai.com", "http://api.openai.com")
        assert not BaseUrlGuard.same_origin("https://api.openai.com", "https://evil.com")
        assert not BaseUrlGuard.same_origin("https://api.openai.com:443", "https://api.openai.com:8443")

        guard = BaseUrlGuard(block_private=True, resolver=lambda _h: ["1.1.1.1"])
        assert guard.check_redirect("https://api.openai.com/v1/chat", "https://evil.com/steal") is not None
        assert guard.check_redirect("https://api.openai.com/v1/chat", "/v1/chat2") is None

"""AES-256-GCM BYOK API key encryption (12-byte IV + ciphertext + 16-byte tag, Base64)."""

from __future__ import annotations

import base64
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from wiib_common.config import Settings

IV_LEN = 12
TAG_LEN = 16
KEY_LEN = 32


class ApiKeyCrypto:
    """AES-256-GCM key cipher wire-compatible with upstream Java ApiKeyCrypto.

    Format: Base64(iv[12] || ciphertext || tag[16]).
    Master key comes from WIIB_TRADER_KEY_SECRET (Base64-encoded 32 bytes).
    """

    def __init__(self, secret_base64: str | None = None) -> None:
        self._aesgcm: AESGCM | None = None
        if secret_base64 is not None and secret_base64.strip():
            raw = base64.b64decode(secret_base64.strip(), validate=True)
            if len(raw) != KEY_LEN:
                raise ValueError("WIIB_TRADER_KEY_SECRET must decode to exactly 32 bytes")
            self._aesgcm = AESGCM(raw)

    @classmethod
    def from_settings(cls, settings: Settings) -> ApiKeyCrypto:
        return cls(settings.wiib_trader_key_secret)

    @property
    def configured(self) -> bool:
        return self._aesgcm is not None

    def _require_cipher(self) -> AESGCM:
        if self._aesgcm is None:
            raise RuntimeError("WIIB_TRADER_KEY_SECRET is not configured; cannot encrypt/decrypt API keys")
        return self._aesgcm

    def encrypt(self, plaintext: str) -> str:
        """Encrypt plaintext UTF-8 API key into Base64(iv[12] || ct || tag[16])."""
        cipher = self._require_cipher()
        iv = os.urandom(IV_LEN)
        ct_and_tag = cipher.encrypt(iv, plaintext.encode("utf-8"), None)
        return base64.b64encode(iv + ct_and_tag).decode("ascii")

    def decrypt(self, encrypted_base64: str) -> str:
        """Decrypt Base64(iv[12] || ct || tag[16]) back to plaintext UTF-8 string."""
        cipher = self._require_cipher()
        try:
            raw = base64.b64decode(encrypted_base64.strip(), validate=True)
            if len(raw) < IV_LEN + TAG_LEN:
                raise ValueError("ciphertext too short")
            iv = raw[:IV_LEN]
            ct_and_tag = raw[IV_LEN:]
            plain = cipher.decrypt(iv, ct_and_tag, None)
            return plain.decode("utf-8")
        except Exception as exc:
            # Never expose ciphertext or key details in error messages.
            raise RuntimeError("API key decryption failed") from exc

    @staticmethod
    def tail_of_plain(plaintext: str | None) -> str:
        """Return only the last 4 characters of a plaintext API key (or '****' if <=4 chars)."""
        if not plaintext:
            return "****"
        return plaintext[-4:] if len(plaintext) > 4 else "****"

    def key_tail(self, encrypted_base64: str) -> str:
        """Decrypt and return only the last 4 chars (or '????' if decryption fails)."""
        try:
            return self.tail_of_plain(self.decrypt(encrypted_base64))
        except Exception:
            return "????"

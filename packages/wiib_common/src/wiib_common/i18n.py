"""Internationalization: X-Lang ASGI middleware, ContextVar, and YAML MessageCatalog."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from contextvars import ContextVar, Token
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from starlette.types import ASGIApp, Receive, Scope, Send

from wiib_common.enums import AgentLang

logger = logging.getLogger(__name__)

_REQUEST_LANG: ContextVar[AgentLang] = ContextVar("wiib_request_lang", default=AgentLang.ZH)

_DOUBLE_BRACE_RE = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")
_SINGLE_BRACE_RE = re.compile(r"\{(\w+)\}")

DEFAULT_MESSAGES_DIR = Path(__file__).resolve().parent / "resources" / "messages"


class RequestLang:
    """Per-request UI language propagated via ContextVar (from X-Lang header)."""

    HEADER = "X-Lang"

    @staticmethod
    def current() -> AgentLang:
        return _REQUEST_LANG.get()

    @staticmethod
    def set(lang: AgentLang) -> Token[AgentLang]:
        return _REQUEST_LANG.set(lang)

    @staticmethod
    def reset(token: Token[AgentLang]) -> None:
        _REQUEST_LANG.reset(token)


class RequestLangMiddleware:
    """Pure ASGI middleware extracting X-Lang header into RequestLang ContextVar."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        lang_value: str | None = None
        for key, value in scope.get("headers", ()):
            if key.lower() == b"x-lang":
                lang_value = value.decode("latin-1")
                break

        token = RequestLang.set(AgentLang.of(lang_value))
        try:
            await self.app(scope, receive, send)
        finally:
            RequestLang.reset(token)


def _flatten_yaml(data: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested YAML mappings into dot-separated string keys (matching Spring YamlPropertiesFactoryBean)."""
    out: dict[str, str] = {}
    if isinstance(data, Mapping):
        for k, v in data.items():
            key_part = str(k)
            full_key = f"{prefix}.{key_part}" if prefix else key_part
            if isinstance(v, Mapping):
                out.update(_flatten_yaml(v, full_key))
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    out.update(_flatten_yaml(item, f"{full_key}[{idx}]"))
            elif v is not None:
                out[full_key] = str(v)
    elif prefix and data is not None:
        out[prefix] = str(data)
    return out


class LangBundle:
    """Loads <root>/<lang>/*.yml into an immutable in-memory dot-key map with zh fallback."""

    FALLBACK = AgentLang.ZH

    def __init__(self, what: str, root_dir: Path) -> None:
        self.what = what
        self.root_dir = Path(root_dir)
        self._by_lang: dict[AgentLang, dict[str, str]] = self._load(self.root_dir)

    def _load(self, root_dir: Path) -> dict[AgentLang, dict[str, str]]:
        if not root_dir.is_dir():
            raise FileNotFoundError(f"{self.what} directory does not exist: {root_dir}")

        result: dict[AgentLang, dict[str, str]] = {}
        for yml_file in sorted(root_dir.glob("*/*.yml")):
            lang_code = yml_file.parent.name
            lang = AgentLang.find(lang_code)
            if lang is None:
                raise ValueError(
                    f"{self.what} language directory '{lang_code}' has no matching AgentLang constant"
                )
            with yml_file.open("r", encoding="utf-8") as fh:
                parsed = yaml.safe_load(fh)
            if parsed is None:
                continue
            flattened = _flatten_yaml(parsed)
            bucket = result.setdefault(lang, {})
            for key, value in flattened.items():
                if key in bucket:
                    raise ValueError(
                        f"{self.what} duplicate key [{key}] in {lang_code} (file: {yml_file.name})"
                    )
                bucket[key] = value
            logger.debug("%s loaded %s/%s (%d keys)", self.what, lang_code, yml_file.name, len(flattened))

        if self.FALLBACK not in result:
            raise ValueError(f"{self.what} missing fallback language directory '{self.FALLBACK.value}' in {root_dir}")
        return result

    def find(self, lang: AgentLang | None, key: str) -> str | None:
        target = lang or self.FALLBACK
        text = self._by_lang.get(target, {}).get(key)
        if text is not None:
            return text
        fallback = self._by_lang[self.FALLBACK].get(key)
        if fallback is not None and target != self.FALLBACK:
            logger.warning(
                "%s missing key [%s] for lang '%s', falling back to '%s'",
                self.what,
                key,
                target.value,
                self.FALLBACK.value,
            )
        return fallback

    def get(
        self,
        lang: AgentLang | None,
        key: str,
        vars: Mapping[str, Any] | None = None,
        args: tuple[Any, ...] = (),
    ) -> str:
        template = self.find(lang, key)
        if template is None:
            raise KeyError(
                f"{self.what} missing key [{key}]: fallback '{self.FALLBACK.value}' must define it"
            )
        return self._render(key, template, vars or {}, args)

    def _render(
        self,
        key: str,
        template: str,
        vars: Mapping[str, Any],
        args: tuple[Any, ...],
    ) -> str:
        def replace_double(match: re.Match[str]) -> str:
            name = match.group(1)
            if name in vars and vars[name] is not None:
                return str(vars[name])
            if name.isdigit() and int(name) < len(args):
                return str(args[int(name)])
            raise ValueError(f"{self.what} [{key}] missing placeholder value for {{{{{name}}}}}")

        rendered = _DOUBLE_BRACE_RE.sub(replace_double, template)

        if vars or args:
            def replace_single(match: re.Match[str]) -> str:
                name = match.group(1)
                if name in vars and vars[name] is not None:
                    return str(vars[name])
                if name.isdigit() and int(name) < len(args):
                    return str(args[int(name)])
                return match.group(0)

            rendered = _SINGLE_BRACE_RE.sub(replace_single, rendered)

        return rendered

    def keys(self, lang: AgentLang = AgentLang.ZH) -> frozenset[str]:
        return frozenset(self._by_lang.get(lang, {}).keys())


class MessageCatalog:
    """UI / error message catalog backed by resources/messages/{zh,en}/*.yml."""

    def __init__(self, messages_dir: Path | None = None) -> None:
        self.bundle = LangBundle("messages", messages_dir or DEFAULT_MESSAGES_DIR)

    def get(
        self,
        key: str,
        vars: Mapping[str, Any] | None = None,
        *,
        lang: AgentLang | None = None,
        args: tuple[Any, ...] = (),
    ) -> str:
        target_lang = lang if lang is not None else RequestLang.current()
        return self.bundle.get(target_lang, key, vars=vars, args=args)

    def get_for_lang(
        self,
        lang: AgentLang | str,
        key: str,
        vars: Mapping[str, Any] | None = None,
        args: tuple[Any, ...] = (),
    ) -> str:
        resolved = lang if isinstance(lang, AgentLang) else AgentLang.of(lang)
        return self.bundle.get(resolved, key, vars=vars, args=args)

    def find(self, key: str, *, lang: AgentLang | None = None) -> str | None:
        target_lang = lang if lang is not None else RequestLang.current()
        return self.bundle.find(target_lang, key)


@lru_cache(maxsize=1)
def get_message_catalog() -> MessageCatalog:
    """Return the shared singleton MessageCatalog."""
    return MessageCatalog()

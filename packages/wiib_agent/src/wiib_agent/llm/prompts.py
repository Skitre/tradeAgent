"""Bilingual PromptCatalog and LocalizedToolCallbacks for wiib_agent."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from wiib_agent.llm.types import ToolContext, ToolDef
from wiib_common.enums import AgentLang
from wiib_common.i18n import LangBundle

logger = logging.getLogger(__name__)

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "resources" / "prompts"


class PromptCatalog:
    """Loads all 20 bilingual YAML prompt files (prompts/{zh,en}/*.yml) with placeholder rendering."""

    def __init__(self, prompts_dir: Path | None = None) -> None:
        self.bundle = LangBundle("prompts", prompts_dir or DEFAULT_PROMPTS_DIR)

    def get(
        self,
        lang: AgentLang | str | None,
        key: str,
        vars: Mapping[str, Any] | None = None,
    ) -> str:
        resolved = lang if isinstance(lang, AgentLang) else AgentLang.of(lang)
        return self.bundle.get(resolved, key, vars=vars)

    def find(
        self,
        lang: AgentLang | str | None,
        key: str,
        vars: Mapping[str, Any] | None = None,
    ) -> str | None:
        resolved = lang if isinstance(lang, AgentLang) else AgentLang.of(lang)
        template = self.bundle.find(resolved, key)
        if template is None:
            return None
        if vars is None:
            return template
        return self.bundle._render(key, template, vars, ())

    def keys(self, lang: AgentLang | str = AgentLang.ZH) -> frozenset[str]:
        resolved = lang if isinstance(lang, AgentLang) else AgentLang.of(lang)
        return self.bundle.keys(resolved)


@lru_cache(maxsize=1)
def get_prompt_catalog() -> PromptCatalog:
    """Return the shared singleton PromptCatalog."""
    return PromptCatalog()


class LocalizedToolCallbacks:
    """Localizes ToolDef descriptions from tool.yml, sorts deterministically, and wraps errors as JSON."""

    MAX_REASON_CHARS = 300

    def __init__(self, catalog: PromptCatalog | None = None) -> None:
        self.catalog = catalog or get_prompt_catalog()

    def localize(self, lang: AgentLang | str, tools: Sequence[ToolDef]) -> list[ToolDef]:
        """Attach localized `tool.<name>` description, wrap with failure-as-result, and sort by name."""
        resolved = lang if isinstance(lang, AgentLang) else AgentLang.of(lang)
        localized: list[ToolDef] = []
        for tool in tools:
            desc = self.catalog.get(resolved, f"tool.{tool.name}")
            wrapped = self._wrap_failure_as_result(tool.with_description(desc))
            localized.append(wrapped)
        localized.sort(key=lambda t: t.name)
        return localized

    def _wrap_failure_as_result(self, tool: ToolDef) -> ToolDef:
        inner_handler = tool.handler
        name = tool.name
        max_chars = self.MAX_REASON_CHARS

        async def safe_handler(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
            try:
                if tool.needs_context:
                    return await inner_handler(args, ctx)
                return await inner_handler(args)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
                if len(reason) > max_chars:
                    reason = reason[:max_chars] + "…"
                logger.warning("[Tool] %s failed, returning error JSON to model: %s", name, reason)
                return json.dumps(
                    {"available": False, "reason": f"{name} failed: {reason}"},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )

        return ToolDef(
            name=tool.name,
            description=tool.description,
            input_schema=tool.input_schema,
            handler=safe_handler,
            serial=tool.serial,
            needs_context=True,
        )

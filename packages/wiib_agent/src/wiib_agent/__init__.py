"""wiib_agent: BYOK LLM trading agents, chat workbench, prompt generator, replay coach, and embedded quant module."""

from __future__ import annotations

from typing import Any

_APP_EXPORTS = frozenset(
    {
        "AgentRuntime",
        "CoreLlmClientBridge",
        "CoreLlmClientFactory",
        "CorePromptCatalogAdapter",
        "CoreReactLoopBridge",
        "CoreToolBuilderBridge",
        "QuantMarketDataBridge",
        "SimTradeClientBridge",
        "SimUserLangResolver",
        "app",
        "create_app",
    }
)


def __getattr__(name: str) -> Any:
    if name in _APP_EXPORTS:
        from wiib_agent import app as app_mod

        return getattr(app_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_APP_EXPORTS)

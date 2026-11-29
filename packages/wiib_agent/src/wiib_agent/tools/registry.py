"""ToolRegistry factory assembling localized toolkits for every wiib_agent device (all 41 tools)."""

from __future__ import annotations

from collections.abc import Sequence

from wiib_agent.llm.prompts import LocalizedToolCallbacks, PromptCatalog, get_prompt_catalog
from wiib_agent.llm.types import ToolDef
from wiib_agent.tools.data_tools import DataTools
from wiib_agent.tools.device_tools import DeviceTools
from wiib_agent.tools.trade_tools import SERIAL_TOOLS, TradeTools
from wiib_agent.tools.workbench_tools import WorkbenchTools
from wiib_common.enums import AgentLang

ALL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        # TradeTools (9 serial)
        "get_account",
        "open_position",
        "close_position",
        "reverse_position",
        "set_stop_loss",
        "set_take_profit",
        "write_plan",
        "cancel_order",
        "set_watch",
        # DataTools (15)
        "market_snapshot",
        "option_iv",
        "funding_history",
        "orderbook_depth",
        "klines",
        "indicators",
        "kline_structure",
        "derivatives_history",
        "news_search",
        "news_archive",
        "econ_calendar",
        "whale_positions",
        "fund_flows",
        "cross_asset_snapshot",
        "web_search",
        # WorkbenchTools (12)
        "run_deep_analysis",
        "analyze_my_behavior",
        "delegate",
        "trader_list",
        "trader_overview",
        "trader_positions",
        "trader_decisions",
        "trader_plans",
        "trader_trades",
        "wake_trader",
        "review_trader_now",
        "leave_note_to_trader",
        # DeviceTools (5)
        "round_detail",
        "trade_history",
        "trader_play_stats",
        "ask_user",
        "write_draft",
    }
)


class ToolRegistry:
    """Central factory localizing & assembling tool sets for all 7 LLM devices."""

    SERIAL_TOOLS = SERIAL_TOOLS
    ALL_TOOL_NAMES = ALL_TOOL_NAMES

    def __init__(self, catalog: PromptCatalog | None = None) -> None:
        self.catalog = catalog or get_prompt_catalog()
        self.localizer = LocalizedToolCallbacks(self.catalog)

    def localize(self, lang: AgentLang | str, tools: Sequence[ToolDef]) -> list[ToolDef]:
        return self.localizer.localize(lang, tools)

    def for_trader(
        self,
        lang: AgentLang | str,
        *,
        trade_tools: TradeTools,
        data_tools: DataTools,
        include_web_search: bool = False,
    ) -> list[ToolDef]:
        """Autonomous AI Trader: 9 serial trade tools + 13 data tools + optional web_search."""
        tools: list[ToolDef] = [
            *trade_tools.tool_defs(),
            *data_tools.all_tool_defs(include_archive=False, include_web_search=include_web_search),
        ]
        return self.localize(lang, tools)

    def for_debrief(
        self,
        lang: AgentLang | str,
        *,
        device_tools: DeviceTools,
        data_tools: DataTools,
    ) -> list[ToolDef]:
        """Single-Trade Debrief Agent: 6 read-only historical tools."""
        tools: list[ToolDef] = [
            *device_tools.debrief_tool_defs(),
            *data_tools.indicator_tool_defs(),
            data_tools.news_archive_tool_def(),
        ]
        return self.localize(lang, tools)

    def for_workbench(
        self,
        lang: AgentLang | str,
        *,
        data_tools: DataTools,
        workbench_tools: WorkbenchTools,
        include_web_search: bool = False,
    ) -> list[ToolDef]:
        """Chat Workbench Main Agent: 13 data tools + 12 workbench tools + optional Antigravity web_search."""
        tools: list[ToolDef] = [
            *data_tools.all_tool_defs(include_archive=False, include_web_search=include_web_search),
            *workbench_tools.all_tool_defs(),
        ]
        return self.localize(lang, tools)

    def for_researcher(
        self,
        lang: AgentLang | str,
        *,
        data_tools: DataTools,
        include_web_search: bool = False,
    ) -> list[ToolDef]:
        """Delegate `researcher` worker: news_search + optional Antigravity web_search."""
        tools = [data_tools.news_search_tool_def()]
        if include_web_search:
            tools.append(data_tools.web_search_tool_def())
        return self.localize(lang, tools)

    def for_analyst(
        self,
        lang: AgentLang | str,
        *,
        data_tools: DataTools,
    ) -> list[ToolDef]:
        """Delegate `analyst` worker: 4 market tools + 3 indicator tools."""
        tools = [*data_tools.market_tool_defs(), *data_tools.indicator_tool_defs()]
        return self.localize(lang, tools)

    def for_prompt_gen(
        self,
        lang: AgentLang | str,
        *,
        workbench_tools: WorkbenchTools,
        device_tools: DeviceTools,
    ) -> list[ToolDef]:
        """Prompt Generator: 5 trader query tools (excluding trader_list) + 3 PromptGen tools."""
        tools = [
            *workbench_tools.trader_query_tool_defs(include_list=False),
            *device_tools.prompt_gen_tool_defs(),
        ]
        return self.localize(lang, tools)

    def all_localized(
        self,
        lang: AgentLang | str,
        *,
        trade_tools: TradeTools,
        data_tools: DataTools,
        workbench_tools: WorkbenchTools,
        device_tools: DeviceTools,
    ) -> list[ToolDef]:
        """Return all 41 tools localized and sorted by name."""
        tools: list[ToolDef] = [
            *trade_tools.tool_defs(),
            *data_tools.all_tool_defs(include_archive=True, include_web_search=True),
            *workbench_tools.all_tool_defs(),
            *device_tools.all_tool_defs(),
        ]
        return self.localize(lang, tools)

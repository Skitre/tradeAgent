"""Unit tests for config, single-user auth, enums, i18n, schemas, and db JSONB codecs."""

from __future__ import annotations

import base64
import json
import logging
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

import wiib_common
from wiib_common.auth import (
    ADMIN_USER_ID,
    DEFAULT_USER_ID,
    get_current_user_id,
    get_optional_user_id,
    require_admin,
)
from wiib_common.config import (
    DEFAULT_DEV_INTERNAL_API_TOKEN,
    DEFAULT_DEV_TRADER_KEY_SECRET,
    Settings,
    default_dev_trader_key_secret,
)
from wiib_common.db import decode_jsonb, encode_jsonb
from wiib_common.enums import (
    AgentLang,
    ApiProtocol,
    ErrorCode,
    LedgerBizType,
    LedgerWallet,
    StreamStatus,
)
from wiib_common.exceptions import BizException
from wiib_common.i18n import LangBundle, MessageCatalog, RequestLang, get_message_catalog
from wiib_common.runtime import collect_process_metrics
from wiib_common.schemas import (
    CryptoPositionDTO,
    FuturesPositionDTO,
    PageResult,
    Result,
    SlTpItem,
    StreamHealthItem,
    StreamHealthSnapshot,
    TradeEvent,
    UserDTO,
    UserLedgerDTO,
)


def test_settings_pg_dsn_explicit_values_and_ssrf_toggle(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("PG_HOST", "db.internal")
    monkeypatch.setenv("PG_PORT", "5433")
    monkeypatch.setenv("PG_DB", "wiib_test")
    monkeypatch.setenv("PG_USER", "alice")
    monkeypatch.setenv("PG_PASSWORD", "p@ss:1")
    monkeypatch.setenv("INTERNAL_API_TOKEN", "custom-internal-token")
    custom_key = base64.b64encode(b"0123456789abcdef0123456789abcdef").decode("ascii")
    monkeypatch.setenv("WIIB_TRADER_KEY_SECRET", custom_key)
    monkeypatch.setenv("WIIB_TRADER_BASEURL_ALLOWLIST", "cliproxyapi, 10.0.0.1")
    monkeypatch.setenv("WIIB_TRADER_SSRF_BLOCK_PRIVATE", "true")

    with caplog.at_level(logging.WARNING, logger="wiib_common.config"):
        s = Settings(_env_file=None)

    assert s.pg_dsn == "postgresql://alice:p%40ss%3A1@db.internal:5433/wiib_test"
    assert s.internal_api_token == "custom-internal-token"
    assert s.wiib_trader_key_secret == custom_key
    assert s.wiib_trader_ssrf_block_private is True
    assert s.trader_baseurl_allowlist_items == ["cliproxyapi", "10.0.0.1"]
    assert caplog.records == []


def test_settings_local_dev_fallbacks_and_warnings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("INTERNAL_API_TOKEN", raising=False)
    monkeypatch.delenv("WIIB_TRADER_KEY_SECRET", raising=False)
    monkeypatch.delenv("WIIB_TRADER_SSRF_BLOCK_PRIVATE", raising=False)

    with caplog.at_level(logging.WARNING, logger="wiib_common.config"):
        s = Settings(_env_file=None)

    assert s.internal_api_token == DEFAULT_DEV_INTERNAL_API_TOKEN
    assert s.internal_api_token == "wiib-local-internal-token"
    assert s.wiib_trader_key_secret == DEFAULT_DEV_TRADER_KEY_SECRET
    assert s.wiib_trader_key_secret == default_dev_trader_key_secret()
    assert len(base64.b64decode(s.wiib_trader_key_secret, validate=True)) == 32
    assert s.wiib_trader_ssrf_block_private is False

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("INTERNAL_API_TOKEN" in m for m in messages)
    assert any("WIIB_TRADER_KEY_SECRET" in m for m in messages)

    # Blank strings in env also trigger safe local fallbacks deterministically
    monkeypatch.setenv("INTERNAL_API_TOKEN", "   ")
    monkeypatch.setenv("WIIB_TRADER_KEY_SECRET", "")
    s2 = Settings(_env_file=None)
    assert s2.internal_api_token == DEFAULT_DEV_INTERNAL_API_TOKEN
    assert s2.wiib_trader_key_secret == s.wiib_trader_key_secret

    # Removed multi-user / Sentinel / blue-green settings are absent
    for removed_attr in (
        "linuxdo_client_id",
        "google_client_id",
        "password_login_enabled",
        "admin_password",
        "redis_sentinel_enabled",
        "use_sentinel",
        "wiib_slot",
        "wiib_version",
    ):
        assert not hasattr(s, removed_attr)


async def test_single_user_auth_helpers_direct() -> None:
    assert DEFAULT_USER_ID == 1
    assert ADMIN_USER_ID == 1
    assert await get_current_user_id() == 1
    assert await get_optional_user_id() == 1
    assert await require_admin() == 1


def test_top_level_exports_and_removed_symbols() -> None:
    assert wiib_common.DEFAULT_USER_ID == 1
    assert wiib_common.PacedJobGuard is not None
    assert wiib_common.collect_process_metrics is collect_process_metrics

    for removed in (
        "SessionStore",
        "SATOKEN_HEADER",
        "NotLoginException",
        "HandoverManager",
        "HandoverPolicy",
        "HandoverRole",
        "HandoverStatus",
        "HandoverNote",
        "HandoverConflictError",
        "RequestGate",
        "create_handoff_router",
        "TokenBucketLimiter",
        "RateLimitBucket",
        "RateLimiterType",
        "RateLimiterScope",
        "ClientIp",
        "CommentDTO",
    ):
        assert not hasattr(wiib_common, removed)


def test_error_codes_complete_and_localized_in_both_languages() -> None:
    catalog = get_message_catalog()
    assert len(ErrorCode) == 77
    assert ErrorCode.SUCCESS == 0
    assert ErrorCode.CHAT_SERVICE_UPDATING == 2212
    assert ErrorCode.of(1766) is ErrorCode.FUTURES_LIQUIDATING
    assert ErrorCode.of(99999) is None

    for ec in ErrorCode:
        zh = catalog.get_for_lang(AgentLang.ZH, ec.msg_key)
        en = catalog.get_for_lang(AgentLang.EN, ec.msg_key)
        assert zh and isinstance(zh, str), f"Missing zh message for {ec.name}"
        assert en and isinstance(en, str), f"Missing en message for {ec.name}"


def test_ledger_enums_exact_counts_and_groups() -> None:
    assert len(LedgerWallet) == 6
    assert len(LedgerBizType) == 45

    group_counts: dict[str, int] = {}
    for biz in LedgerBizType:
        group_counts[biz.group] = group_counts.get(biz.group, 0) + 1
        opt = biz.to_option()
        assert opt == {"name": biz.value, "label": biz.label, "group": biz.group}

    assert group_counts == {"合约": 17, "现货": 8, "游戏": 9, "划转": 2, "杠杆": 5, "其它": 4}


def test_api_protocol_enum() -> None:
    assert ApiProtocol.normalize(None) == "openai"
    assert ApiProtocol.normalize("  ANTHROPIC ") == "anthropic"
    assert ApiProtocol.is_valid("gemini") is True
    assert ApiProtocol.is_valid("unknown") is False
    assert ApiProtocol.supports_server_search("openai") is False
    assert ApiProtocol.supports_server_search("responses") is True
    assert ApiProtocol.supports_server_search("anthropic") is True
    assert ApiProtocol.supports_server_search("gemini") is True


def test_i18n_interpolation_fallback_and_validation(tmp_path: Path) -> None:
    catalog = get_message_catalog()
    assert catalog.get_for_lang("zh", "error.request.missingParam", {"name": "symbol"}) == "缺少参数: symbol"
    assert catalog.get_for_lang("en", "error.request.missingParam", {"name": "symbol"}) == "Missing parameter: symbol"
    assert catalog.get_for_lang("zh", "error.simDetail", {"text": "失败", "detail": "min=5"}) == "失败（min=5）"

    # ContextVar propagation
    tok = RequestLang.set(AgentLang.EN)
    try:
        assert catalog.get("error.balanceNotEnough") == "Not enough balance"
        exc = BizException(ErrorCode.BALANCE_NOT_ENOUGH)
        assert exc.render(catalog) == "Not enough balance"
    finally:
        RequestLang.reset(tok)
    assert RequestLang.current() is AgentLang.ZH

    # Custom bundle: fallback zh, missing placeholder raises, duplicate key raises
    (tmp_path / "zh").mkdir()
    (tmp_path / "en").mkdir()
    (tmp_path / "zh" / "demo.yml").write_text(
        "demo:\n  onlyZh: '仅中文 {{who}}'\n  pos: 'Hi {0}'\n",
        encoding="utf-8",
    )
    (tmp_path / "en" / "demo.yml").write_text("demo:\n  hello: 'Hello {{who}}'\n", encoding="utf-8")
    custom = MessageCatalog(tmp_path)
    assert custom.get_for_lang("en", "demo.onlyZh", {"who": "Bob"}) == "仅中文 Bob"
    assert custom.get_for_lang("zh", "demo.pos", args=("Alice",)) == "Hi Alice"
    with pytest.raises(ValueError, match="missing placeholder"):
        custom.get_for_lang("en", "demo.hello")
    with pytest.raises(KeyError):
        custom.get_for_lang("zh", "demo.nonexistent")

    # Duplicate key detection
    (tmp_path / "zh" / "dup.yml").write_text("demo:\n  onlyZh: 'collision'\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        LangBundle("dup", tmp_path)


def test_camel_schemas_and_decimal_json_serialization() -> None:
    user = UserDTO(
        id=1,
        username="admin",
        balance=Decimal("10000.50"),
        frozen_balance=Decimal("250.00"),
        bankrupt_reset_date=date(2026, 11, 28),
    )
    res = Result.ok(user)
    dumped = res.to_camel_dict()
    assert dumped["code"] == 0
    assert dumped["msg"] is None
    assert dumped["data"]["frozenBalance"] == 250.0
    assert isinstance(dumped["data"]["balance"], float)
    assert dumped["data"]["bankruptResetDate"] == "2026-11-28"

    # Python mode preserves Decimal precision
    py_dump = user.model_dump()
    assert isinstance(py_dump["balance"], Decimal)

    # PageResult
    page = PageResult.of(records=[user], total=45, current=2, size=20)
    assert page.pages == 3
    assert page.to_camel_dict()["total"] == 45

    # Computed fields
    pos = CryptoPositionDTO(id=1, symbol="BTCUSDT", quantity=Decimal("1.5"), frozen_quantity=Decimal("0.25"))
    assert pos.to_camel_dict()["totalQuantity"] == 1.75

    ledger = UserLedgerDTO(
        id=10,
        user_id=1,
        wallet=LedgerWallet.BALANCE,
        biz_type=LedgerBizType.FUTURES_OPEN_MARGIN,
        delta=Decimal("-100.00"),
        balance_after=Decimal("9900.00"),
        created_at=datetime(2026, 11, 27, 12, 30, 0),
    )
    ld = ledger.to_camel_dict()
    assert ld["bizType"] == "FUTURES_OPEN_MARGIN"
    assert ld["bizTypeLabel"] == "合约开仓保证金"
    assert ld["balanceAfter"] == 9900.0
    assert ld["createdAt"] == "2026-11-27T12:30:00"

    # Nested SlTpItem & FuturesPositionDTO & TradeEvent & StreamHealthSnapshot
    fp = FuturesPositionDTO(
        id=5,
        user_id=1,
        symbol="BTCUSDT",
        side="LONG",
        leverage=10,
        quantity=Decimal("0.1"),
        entry_price=Decimal("65000.5"),
        margin=Decimal("650.01"),
        status="OPEN",
        stop_losses=[SlTpItem(id="sl1", price=Decimal("60000"), quantity=Decimal("0.1"), created_at=1000)],
    )
    fp_json = json.loads(fp.to_camel_json())
    assert fp_json["entryPrice"] == 65000.5
    assert fp_json["stopLosses"][0]["price"] == 60000.0

    te = TradeEvent(type=TradeEvent.STOP_LOSS, user_id=2, symbol="BTCUSDT", at=1700000000000)
    assert TradeEvent.STREAM == "stream:trade-event"
    assert te.to_camel_dict()["userId"] == 2

    snap = StreamHealthSnapshot(
        version=3,
        streams=[StreamHealthItem(name="Spot", status=StreamStatus.CONNECTED, last_message_at=12345)],
    )
    assert snap.to_camel_dict()["streams"][0]["lastMessageAt"] == 12345


def test_jsonb_codec_preserves_decimals() -> None:
    encoded = encode_jsonb({"price": Decimal("65432.1234"), "items": [SlTpItem(id="a", price=Decimal("1.25"))]})
    decoded = decode_jsonb(encoded)
    assert decoded["price"] == Decimal("65432.1234")
    assert decoded["items"][0]["price"] == Decimal("1.25")


def test_collect_process_metrics_shape() -> None:
    pm = collect_process_metrics().to_camel_dict()
    assert set(pm.keys()) == {"heap", "nonHeap", "thread", "gc", "cpuPct", "uptimeSec"}
    assert set(pm["heap"].keys()) == {"used", "committed", "max"}
    assert set(pm["thread"].keys()) == {"current", "peak", "daemon"}
    assert len(pm["gc"]) >= 3

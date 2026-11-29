"""Shared ephemeral redis-server fixture and transactional in-memory PG harness for test_core_*.py."""

from __future__ import annotations

import copy
import re
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pytest
import pytest_asyncio

from wiib_common.enums import LedgerWallet
from wiib_common.market.symbols import round2, round8, to_decimal
from wiib_common.redis_client import RedisClient

_ZERO = Decimal("0")


class FakeUniqueViolationError(Exception):
    sqlstate = "23505"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_ephemeral_redis() -> tuple[subprocess.Popen[bytes], int, str]:
    redis_bin = shutil.which("redis-server")
    if not redis_bin:
        pytest.skip("redis-server binary not found on PATH")
    port = _free_port()
    tmpdir = tempfile.mkdtemp(prefix="wiib_sim_core_redis_")
    proc = subprocess.Popen(
        [
            redis_bin,
            "--port",
            str(port),
            "--bind",
            "127.0.0.1",
            "--save",
            "",
            "--appendonly",
            "no",
            "--dir",
            tmpdir,
            "--loglevel",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return proc, port, tmpdir
        except OSError:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError(f"ephemeral redis-server failed to start on port {port}")


@pytest.fixture(scope="session", name="redis_server_url")
def redis_server_url_fixture() -> Iterator[str]:
    proc, port, tmpdir = start_ephemeral_redis()
    try:
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest_asyncio.fixture(name="redis_client")
async def redis_client_fixture(redis_server_url: str) -> AsyncIterator[RedisClient]:
    client = RedisClient.from_url(redis_server_url)
    await client.raw.flushdb()
    try:
        yield client
    finally:
        await client.raw.flushdb()
        await client.close()


def _norm_sql(query: str) -> str:
    return re.sub(r"\s+", " ", query).strip()


class FakeDatabase:
    """Transactional in-memory PostgreSQL Database test double faithful to wiib_sim SQL."""

    def __init__(self) -> None:
        self.tables: dict[str, list[dict[str, Any]]] = {
            "user": [],
            "user_ledger": [],
            "user_asset_snapshot": [],
            "bstock": [],
            "crypto_position": [],
            "crypto_order": [],
            "futures_position": [],
            "futures_order": [],
            "prediction_round": [],
            "prediction_bet": [],
            "notification": [],
            "ai_trader": [],
        }
        self.seqs: dict[str, int] = {k: 0 for k in self.tables}

    def next_id(self, table: str) -> int:
        self.seqs[table] = self.seqs.get(table, 0) + 1
        return self.seqs[table]

    def seed_user(
        self,
        *,
        user_id: int | None = None,
        username: str = "alice",
        balance: Decimal = Decimal("10000.00"),
        frozen_balance: Decimal = Decimal("0.00"),
        game_balance: Decimal = Decimal("0.00"),
        margin_loan_principal: Decimal = Decimal("0.00"),
        margin_interest_accrued: Decimal = Decimal("0.00"),
        margin_interest_last_date: date | None = None,
        is_bankrupt: bool = False,
        bankrupt_count: int = 0,
        bankrupt_reset_date: date | None = None,
        linux_do_id: str | None = None,
        lang: str | None = None,
        with_initial_ledger: bool = True,
    ) -> dict[str, Any]:
        uid = user_id if user_id is not None else self.next_id("user")
        if uid > self.seqs["user"]:
            self.seqs["user"] = uid
        now = datetime.now()
        row: dict[str, Any] = {
            "id": uid,
            "linux_do_id": linux_do_id,
            "username": username,
            "avatar": None,
            "balance": to_decimal(balance),
            "frozen_balance": to_decimal(frozen_balance),
            "game_balance": to_decimal(game_balance),
            "margin_loan_principal": to_decimal(margin_loan_principal),
            "margin_interest_accrued": to_decimal(margin_interest_accrued),
            "margin_interest_last_date": margin_interest_last_date,
            "is_bankrupt": is_bankrupt,
            "bankrupt_count": bankrupt_count,
            "bankrupt_at": None,
            "bankrupt_reset_date": bankrupt_reset_date,
            "lang": lang,
            "created_at": now,
            "updated_at": now,
        }
        self.tables["user"].append(row)
        if with_initial_ledger and balance != 0:
            self.tables["user_ledger"].append(
                {
                    "id": self.next_id("user_ledger"),
                    "user_id": uid,
                    "wallet": "BALANCE",
                    "biz_type": "INITIAL_GRANT",
                    "delta": to_decimal(balance),
                    "balance_after": to_decimal(balance),
                    "fee": None,
                    "ref_type": None,
                    "ref_id": None,
                    "symbol": None,
                    "remark": "建号赠送",
                    "created_at": now,
                }
            )
        return row

    def seed_bstock(
        self,
        symbol: str = "NVDABUSDT",
        ticker: str = "NVDA",
        name: str = "英伟达",
        sort: int = 1,
        enabled: bool = True,
    ) -> dict[str, Any]:
        now = datetime.now()
        row = {
            "id": self.next_id("bstock"),
            "symbol": symbol,
            "ticker": ticker,
            "name": name,
            "name_en": ticker,
            "industry": "半导体",
            "description": "",
            "ceo": "",
            "homepage": "",
            "market_cap": None,
            "pe_ratio": None,
            "dividend_yield": None,
            "multiplier": Decimal("1"),
            "week52_high": None,
            "week52_low": None,
            "enabled": enabled,
            "sort": sort,
            "created_at": now,
            "updated_at": now,
        }
        self.tables["bstock"].append(row)
        return row

    @asynccontextmanager
    async def transaction(self, **_kwargs: Any) -> AsyncIterator[FakeConn]:
        snap_tables = copy.deepcopy(self.tables)
        snap_seqs = dict(self.seqs)
        conn = FakeConn(self)
        try:
            yield conn
        except BaseException:
            self.tables = snap_tables
            self.seqs = snap_seqs
            raise

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeConn]:
        yield FakeConn(self)

    async def fetchrow(self, query: str, *args: Any, conn: Any | None = None) -> dict[str, Any] | None:
        return await (conn or FakeConn(self)).fetchrow(query, *args)

    async def fetch(self, query: str, *args: Any, conn: Any | None = None) -> list[dict[str, Any]]:
        return await (conn or FakeConn(self)).fetch(query, *args)

    async def fetchval(self, query: str, *args: Any, column: int = 0, conn: Any | None = None) -> Any:
        return await (conn or FakeConn(self)).fetchval(query, *args, column=column)

    async def execute(self, query: str, *args: Any, conn: Any | None = None) -> str:
        return await (conn or FakeConn(self)).execute(query, *args)


class FakeConn:
    """Executes SQL queries issued by wiib_sim core services against FakeDatabase."""

    def __init__(self, db: FakeDatabase) -> None:
        self.db = db

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        rows = await self.fetch(query, *args)
        return rows[0] if rows else None

    async def fetchval(self, query: str, *args: Any, column: int = 0) -> Any:
        row = await self.fetchrow(query, *args)
        if row is None:
            return None
        vals = list(row.values())
        return vals[column] if column < len(vals) else None

    async def execute(self, query: str, *args: Any) -> str:
        sql = _norm_sql(query)
        rows, tag = self._dispatch(sql, args)
        return tag

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        sql = _norm_sql(query)
        rows, _ = self._dispatch(sql, args)
        return rows

    def _find_user(self, uid: int) -> dict[str, Any] | None:
        return next((u for u in self.db.tables["user"] if u["id"] == uid), None)

    def _dispatch(self, sql: str, args: tuple[Any, ...]) -> tuple[list[dict[str, Any]], str]:
        now = datetime.now()

        # ---------- Ledger ----------
        if sql.startswith("INSERT INTO user_ledger"):
            row = {
                "id": self.db.next_id("user_ledger"),
                "user_id": args[0],
                "wallet": args[1],
                "biz_type": args[2],
                "delta": to_decimal(args[3]),
                "balance_after": to_decimal(args[4]),
                "fee": to_decimal(args[5]) if args[5] is not None else None,
                "ref_type": args[6],
                "ref_id": args[7],
                "symbol": args[8],
                "remark": args[9],
                "created_at": now,
            }
            self.db.tables["user_ledger"].append(row)
            return [row], "INSERT 0 1"

        if sql.startswith("DELETE FROM user_ledger WHERE user_id = $1"):
            before = len(self.db.tables["user_ledger"])
            self.db.tables["user_ledger"] = [r for r in self.db.tables["user_ledger"] if r["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['user_ledger'])}"

        if "FROM user_ledger WHERE" in sql:
            rows = [r for r in self.db.tables["user_ledger"] if r["user_id"] == args[0]]
            pidx = 1
            if "biz_type = $" in sql:
                bt = args[pidx]
                pidx += 1
                rows = [r for r in rows if r["biz_type"] == bt]
            if "id < $" in sql:
                bid = args[pidx]
                pidx += 1
                rows = [r for r in rows if r["id"] < bid]
            lim = int(args[pidx])
            rows.sort(key=lambda r: r["id"], reverse=True)
            return [dict(r) for r in rows[:lim]], f"SELECT {len(rows[:lim])}"

        # ---------- User atomic updates ----------
        if sql.startswith('UPDATE "user" SET balance = balance + $2, updated_at = NOW() WHERE id = $1 AND ($2 >= 0 OR balance + $2 >= 0)'):
            u = self._find_user(args[0])
            delta = to_decimal(args[1])
            if u is None or (delta < 0 and u["balance"] + delta < 0):
                return [], "UPDATE 0"
            u["balance"] = u["balance"] + delta
            u["updated_at"] = now
            return [{"balance": u["balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET balance = balance + $2, updated_at = NOW() WHERE id = $1 RETURNING balance'):
            u = self._find_user(args[0])
            if u is None:
                return [], "UPDATE 0"
            u["balance"] = u["balance"] + to_decimal(args[1])
            u["updated_at"] = now
            return [{"balance": u["balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET balance = balance - $2, frozen_balance = frozen_balance + $2'):
            u = self._find_user(args[0])
            amt = to_decimal(args[1])
            if u is None or u["balance"] < amt:
                return [], "UPDATE 0"
            u["balance"] -= amt
            u["frozen_balance"] += amt
            u["updated_at"] = now
            return [{"balance": u["balance"], "frozen_balance": u["frozen_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET balance = balance + $2, frozen_balance = frozen_balance - $2'):
            u = self._find_user(args[0])
            amt = to_decimal(args[1])
            if u is None or u["frozen_balance"] < amt:
                return [], "UPDATE 0"
            u["balance"] += amt
            u["frozen_balance"] -= amt
            u["updated_at"] = now
            return [{"balance": u["balance"], "frozen_balance": u["frozen_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET frozen_balance = frozen_balance - $2'):
            u = self._find_user(args[0])
            amt = to_decimal(args[1])
            if u is None or u["frozen_balance"] < amt:
                return [], "UPDATE 0"
            u["frozen_balance"] -= amt
            u["updated_at"] = now
            return [{"frozen_balance": u["frozen_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET balance = balance + $2, frozen_balance = frozen_balance + $3'):
            u = self._find_user(args[0])
            bd, fd = to_decimal(args[1]), to_decimal(args[2])
            if u is None or (bd < 0 and u["balance"] + bd < 0) or (fd < 0 and u["frozen_balance"] + fd < 0):
                return [], "UPDATE 0"
            u["balance"] += bd
            u["frozen_balance"] += fd
            u["updated_at"] = now
            return [{"balance": u["balance"], "frozen_balance": u["frozen_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET game_balance = game_balance + $2'):
            u = self._find_user(args[0])
            delta = to_decimal(args[1])
            if u is None or u["game_balance"] + delta < 0:
                return [], "UPDATE 0"
            u["game_balance"] += delta
            u["updated_at"] = now
            return [{"game_balance": u["game_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET balance = balance - $2, game_balance = game_balance + $3'):
            u = self._find_user(args[0])
            amt, net = to_decimal(args[1]), to_decimal(args[2])
            if u is None or u["balance"] < amt:
                return [], "UPDATE 0"
            u["balance"] -= amt
            u["game_balance"] += net
            u["updated_at"] = now
            return [{"balance": u["balance"], "game_balance": u["game_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET game_balance = game_balance - $2, balance = balance + $3'):
            u = self._find_user(args[0])
            amt, net = to_decimal(args[1]), to_decimal(args[2])
            if u is None or u["game_balance"] < amt:
                return [], "UPDATE 0"
            u["game_balance"] -= amt
            u["balance"] += net
            u["updated_at"] = now
            return [{"balance": u["balance"], "game_balance": u["game_balance"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET margin_loan_principal = margin_loan_principal + $2'):
            u = self._find_user(args[0])
            if u is None:
                return [], "UPDATE 0"
            u["margin_loan_principal"] += to_decimal(args[1])
            u["updated_at"] = now
            return [{"margin_loan_principal": u["margin_loan_principal"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET margin_interest_last_date = COALESCE(margin_interest_last_date, $2)'):
            u = self._find_user(args[0])
            if u is None:
                return [], "UPDATE 0"
            if u["margin_interest_last_date"] is None:
                u["margin_interest_last_date"] = args[1]
            u["updated_at"] = now
            return [], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET margin_interest_last_date = NULL, updated_at = NOW() WHERE id = $1 AND margin_loan_principal = 0'):
            u = self._find_user(args[0])
            if u is None or u["margin_loan_principal"] != 0:
                return [], "UPDATE 0"
            u["margin_interest_last_date"] = None
            u["updated_at"] = now
            return [], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET margin_interest_accrued = margin_interest_accrued + $2'):
            u = self._find_user(args[0])
            if u is None or u["is_bankrupt"]:
                return [], "UPDATE 0"
            u["margin_interest_accrued"] += to_decimal(args[1])
            u["margin_interest_last_date"] = args[2]
            u["updated_at"] = now
            return [{"margin_interest_accrued": u["margin_interest_accrued"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET margin_interest_accrued = margin_interest_accrued - $2'):
            u = self._find_user(args[0])
            p_int, p_prin, cred = to_decimal(args[1]), to_decimal(args[2]), to_decimal(args[3])
            if u is None or u["margin_interest_accrued"] < p_int or u["margin_loan_principal"] < p_prin:
                return [], "UPDATE 0"
            u["margin_interest_accrued"] -= p_int
            u["margin_loan_principal"] -= p_prin
            u["balance"] += cred
            u["updated_at"] = now
            return [
                {
                    "margin_interest_accrued": u["margin_interest_accrued"],
                    "margin_loan_principal": u["margin_loan_principal"],
                    "balance": u["balance"],
                }
            ], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET is_bankrupt = TRUE'):
            u = self._find_user(args[0])
            if u is None or u["is_bankrupt"]:
                return [], "UPDATE 0"
            u.update(
                is_bankrupt=True,
                bankrupt_count=u["bankrupt_count"] + 1,
                bankrupt_at=now,
                bankrupt_reset_date=args[1],
                balance=_ZERO,
                frozen_balance=_ZERO,
                game_balance=_ZERO,
                margin_loan_principal=_ZERO,
                margin_interest_accrued=_ZERO,
                margin_interest_last_date=None,
                updated_at=now,
            )
            return [{"id": u["id"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET is_bankrupt = FALSE, balance = $2'):
            u = self._find_user(args[0])
            if u is None or not u["is_bankrupt"] or u["bankrupt_reset_date"] is None or u["bankrupt_reset_date"] > args[2]:
                return [], "UPDATE 0"
            u.update(
                is_bankrupt=False,
                balance=to_decimal(args[1]),
                frozen_balance=_ZERO,
                game_balance=_ZERO,
                margin_loan_principal=_ZERO,
                margin_interest_accrued=_ZERO,
                margin_interest_last_date=None,
                bankrupt_reset_date=None,
                updated_at=now,
            )
            return [{"id": u["id"]}], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET balance = $2, frozen_balance = 0, game_balance = 0'):
            u = self._find_user(args[0])
            if u is None:
                return [], "UPDATE 0"
            u.update(
                balance=to_decimal(args[1]),
                frozen_balance=_ZERO,
                game_balance=_ZERO,
                margin_loan_principal=_ZERO,
                margin_interest_accrued=_ZERO,
                margin_interest_last_date=None,
                is_bankrupt=False,
                bankrupt_count=0,
                bankrupt_at=None,
                bankrupt_reset_date=None,
                updated_at=now,
            )
            return [], "UPDATE 1"

        if sql.startswith('UPDATE "user" SET lang = $2'):
            u = self._find_user(args[0])
            if u is None:
                return [], "UPDATE 0"
            u["lang"] = args[1]
            return [], "UPDATE 1"

        if sql.startswith('DELETE FROM "user" WHERE id = $1'):
            before = len(self.db.tables["user"])
            self.db.tables["user"] = [u for u in self.db.tables["user"] if u["id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['user'])}"

        if sql.startswith('INSERT INTO "user" (id, linux_do_id, username, balance)'):
            if self._find_user(1) is not None:
                return [], "INSERT 0 0"
            row = self.db.seed_user(
                user_id=1,
                linux_do_id="local-admin",
                username="admin",
                balance=to_decimal(args[0]),
                with_initial_ledger=False,
            )
            return [{"id": row["id"]}], "INSERT 0 1"

        if sql.startswith('SELECT COALESCE(MAX(id), 0) FROM "user"'):
            max_id = max((u["id"] for u in self.db.tables["user"]), default=0)
            return [{"coalesce": max_id}], "SELECT 1"

        if sql.startswith("SELECT setval("):
            max_id = max((u["id"] for u in self.db.tables["user"]), default=1)
            self.db.seqs["user"] = max(self.db.seqs["user"], max_id)
            return [{"setval": self.db.seqs["user"]}], "SELECT 1"

        if sql.startswith('INSERT INTO "user" (username, linux_do_id, balance, frozen_balance, is_bankrupt, bankrupt_count)'):
            if any(u["username"] == args[0] for u in self.db.tables["user"]):
                raise FakeUniqueViolationError("duplicate username")
            row = self.db.seed_user(
                username=args[0],
                linux_do_id=args[1],
                balance=to_decimal(args[2]),
                with_initial_ledger=False,
            )
            return [dict(row)], "INSERT 0 1"

        # ---------- User selects ----------
        if sql.startswith('SELECT EXISTS(SELECT 1 FROM "user" WHERE id = $1)'):
            return [{"exists": self._find_user(args[0]) is not None}], "SELECT 1"

        if (
            sql.startswith('SELECT * FROM "user" WHERE id = $1')
            or sql.startswith('SELECT id, is_bankrupt FROM "user" WHERE id = $1')
            or sql.startswith('SELECT username, avatar FROM "user" WHERE id = $1')
            or sql.startswith('SELECT username FROM "user" WHERE id = $1')
        ):
            u = self._find_user(args[0])
            return ([dict(u)] if u is not None else []), "SELECT"

        if (
            sql.startswith('SELECT id, username, avatar FROM "user" WHERE id = ANY($1::bigint[])')
            or sql.startswith('SELECT id, username FROM "user" WHERE id = ANY($1::bigint[])')
        ):
            ids = set(args[0])
            rows = [dict(u) for u in self.db.tables["user"] if u["id"] in ids]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith('SELECT * FROM "user" WHERE linux_do_id = $1'):
            u = next((x for x in self.db.tables["user"] if x["linux_do_id"] == args[0]), None)
            return ([dict(u)] if u else []), "SELECT"

        if sql.startswith('SELECT * FROM "user" WHERE username = $1'):
            u = next((x for x in self.db.tables["user"] if x["username"] == args[0]), None)
            return ([dict(u)] if u else []), "SELECT"

        if sql.startswith('SELECT id FROM "user" WHERE is_bankrupt = FALSE AND margin_loan_principal > 0'):
            rows = [{"id": u["id"]} for u in self.db.tables["user"] if not u["is_bankrupt"] and u["margin_loan_principal"] > 0]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith('SELECT * FROM "user" WHERE is_bankrupt = FALSE AND (margin_loan_principal > 0 OR margin_interest_accrued > 0)'):
            rows = [dict(u) for u in self.db.tables["user"] if not u["is_bankrupt"] and (u["margin_loan_principal"] > 0 or u["margin_interest_accrued"] > 0)]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith('SELECT * FROM "user" WHERE is_bankrupt = TRUE AND bankrupt_reset_date <= $1'):
            rows = [dict(u) for u in self.db.tables["user"] if u["is_bankrupt"] and u["bankrupt_reset_date"] is not None and u["bankrupt_reset_date"] <= args[0]]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith('SELECT * FROM "user" ORDER BY id'):
            rows = sorted((dict(u) for u in self.db.tables["user"]), key=lambda x: x["id"])
            return rows, f"SELECT {len(rows)}"

        # ---------- bStock ----------
        if sql.startswith("SELECT * FROM bstock WHERE enabled = TRUE ORDER BY sort ASC"):
            rows = sorted((dict(b) for b in self.db.tables["bstock"] if b["enabled"]), key=lambda x: x["sort"])
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT symbol FROM bstock WHERE enabled = TRUE"):
            rows = [{"symbol": b["symbol"]} for b in self.db.tables["bstock"] if b["enabled"]]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT symbol FROM bstock"):
            rows = [{"symbol": b["symbol"]} for b in self.db.tables["bstock"]]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM bstock WHERE symbol = $1"):
            b = next((x for x in self.db.tables["bstock"] if x["symbol"] == args[0]), None)
            return ([dict(b)] if b else []), "SELECT"

        # ---------- Crypto Position ----------
        if sql.startswith("SELECT * FROM crypto_position WHERE user_id = $1 AND symbol = $2"):
            p = next((x for x in self.db.tables["crypto_position"] if x["user_id"] == args[0] and x["symbol"] == args[1]), None)
            return ([dict(p)] if p else []), "SELECT"

        if sql.startswith("SELECT * FROM crypto_position WHERE user_id = $1 AND (quantity > 0 OR frozen_quantity > 0)"):
            rows = [dict(x) for x in self.db.tables["crypto_position"] if x["user_id"] == args[0] and (x["quantity"] > 0 or x["frozen_quantity"] > 0)]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM crypto_position WHERE quantity > 0 OR frozen_quantity > 0"):
            rows = [dict(x) for x in self.db.tables["crypto_position"] if x["quantity"] > 0 or x["frozen_quantity"] > 0]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT DISTINCT symbol FROM crypto_position"):
            syms = sorted({x["symbol"] for x in self.db.tables["crypto_position"] if x["quantity"] > 0 or x["frozen_quantity"] > 0})
            return [{"symbol": s} for s in syms], f"SELECT {len(syms)}"

        if sql.startswith("INSERT INTO crypto_position"):
            uid, sym, qty, px = args[0], args[1], to_decimal(args[2]), to_decimal(args[3])
            existing = next((x for x in self.db.tables["crypto_position"] if x["user_id"] == uid and x["symbol"] == sym), None)
            if existing is None:
                self.db.tables["crypto_position"].append(
                    {
                        "id": self.db.next_id("crypto_position"),
                        "user_id": uid,
                        "symbol": sym,
                        "quantity": qty,
                        "frozen_quantity": _ZERO,
                        "avg_cost": px,
                        "created_at": now,
                        "updated_at": now,
                    }
                )
            else:
                old_total = existing["quantity"] + existing["frozen_quantity"]
                existing["avg_cost"] = round8((existing["avg_cost"] * old_total + px * qty) / (old_total + qty))
                existing["quantity"] += qty
                existing["updated_at"] = now
            return [], "INSERT 0 1"

        if sql.startswith("UPDATE crypto_position SET quantity = quantity - $3, updated_at = NOW()"):
            p = next((x for x in self.db.tables["crypto_position"] if x["user_id"] == args[0] and x["symbol"] == args[1] and x["quantity"] >= to_decimal(args[2])), None)
            if p is None:
                return [], "UPDATE 0"
            p["quantity"] -= to_decimal(args[2])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_position SET quantity = quantity - $3, frozen_quantity = frozen_quantity + $3"):
            p = next((x for x in self.db.tables["crypto_position"] if x["user_id"] == args[0] and x["symbol"] == args[1] and x["quantity"] >= to_decimal(args[2])), None)
            if p is None:
                return [], "UPDATE 0"
            p["quantity"] -= to_decimal(args[2])
            p["frozen_quantity"] += to_decimal(args[2])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_position SET quantity = quantity + $3, frozen_quantity = frozen_quantity - $3"):
            p = next((x for x in self.db.tables["crypto_position"] if x["user_id"] == args[0] and x["symbol"] == args[1] and x["frozen_quantity"] >= to_decimal(args[2])), None)
            if p is None:
                return [], "UPDATE 0"
            p["quantity"] += to_decimal(args[2])
            p["frozen_quantity"] -= to_decimal(args[2])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_position SET frozen_quantity = frozen_quantity - $3"):
            p = next((x for x in self.db.tables["crypto_position"] if x["user_id"] == args[0] and x["symbol"] == args[1] and x["frozen_quantity"] >= to_decimal(args[2])), None)
            if p is None:
                return [], "UPDATE 0"
            p["frozen_quantity"] -= to_decimal(args[2])
            return [], "UPDATE 1"

        if sql.startswith("DELETE FROM crypto_position WHERE user_id = $1 AND symbol = $2 AND quantity = 0 AND frozen_quantity = 0"):
            before = len(self.db.tables["crypto_position"])
            self.db.tables["crypto_position"] = [
                x for x in self.db.tables["crypto_position"]
                if not (x["user_id"] == args[0] and x["symbol"] == args[1] and x["quantity"] == 0 and x["frozen_quantity"] == 0)
            ]
            return [], f"DELETE {before - len(self.db.tables['crypto_position'])}"

        if sql.startswith("DELETE FROM crypto_position WHERE user_id = $1"):
            before = len(self.db.tables["crypto_position"])
            self.db.tables["crypto_position"] = [x for x in self.db.tables["crypto_position"] if x["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['crypto_position'])}"

        # ---------- Crypto Order ----------
        if sql.startswith("INSERT INTO crypto_order"):
            row = {
                "id": self.db.next_id("crypto_order"),
                "user_id": args[0],
                "symbol": args[1],
                "order_side": args[2],
                "order_type": args[3],
                "quantity": to_decimal(args[4]),
                "leverage": args[5],
                "limit_price": to_decimal(args[6]) if args[6] is not None else None,
                "frozen_amount": to_decimal(args[7]) if args[7] is not None else None,
                "filled_price": to_decimal(args[8]) if args[8] is not None else None,
                "filled_amount": to_decimal(args[9]) if args[9] is not None else None,
                "commission": to_decimal(args[10]) if args[10] is not None else _ZERO,
                "trigger_price": None,
                "triggered_at": None,
                "status": args[11],
                "created_at": now,
                "updated_at": now,
            }
            self.db.tables["crypto_order"].append(row)
            return [dict(row)], "INSERT 0 1"

        if sql.startswith("SELECT * FROM crypto_order WHERE id = $1"):
            o = next((x for x in self.db.tables["crypto_order"] if x["id"] == args[0]), None)
            return ([dict(o)] if o else []), "SELECT"

        if sql.startswith("SELECT id, symbol, order_side FROM crypto_order WHERE user_id = $1 AND status = 'PENDING'"):
            rows = [dict(x) for x in self.db.tables["crypto_order"] if x["user_id"] == args[0] and x["status"] == "PENDING"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM crypto_order WHERE status = 'PENDING' AND order_type = 'LIMIT'"):
            rows = [dict(x) for x in self.db.tables["crypto_order"] if x["status"] == "PENDING" and x["order_type"] == "LIMIT"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM crypto_order WHERE status = 'TRIGGERED' AND order_type = 'LIMIT'"):
            rows = sorted(
                (dict(x) for x in self.db.tables["crypto_order"] if x["status"] == "TRIGGERED" and x["order_type"] == "LIMIT" and x["id"] > args[0]),
                key=lambda x: x["id"],
            )[: int(args[1])]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM crypto_order WHERE status = 'FILLED' ORDER BY created_at DESC LIMIT 20"):
            rows = sorted((dict(x) for x in self.db.tables["crypto_order"] if x["status"] == "FILLED"), key=lambda x: x["created_at"], reverse=True)[:20]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT COUNT(*) FROM crypto_order WHERE user_id = $1 AND symbol = $2"):
            rows = [x for x in self.db.tables["crypto_order"] if x["user_id"] == args[0] and x["symbol"] == args[1]]
            if "status = $3" in sql:
                rows = [x for x in rows if x["status"] == args[2]]
            return [{"count": len(rows)}], "SELECT 1"

        if sql.startswith("SELECT * FROM crypto_order WHERE user_id = $1 AND symbol = $2"):
            rows = [dict(x) for x in self.db.tables["crypto_order"] if x["user_id"] == args[0] and x["symbol"] == args[1]]
            if "status = $3" in sql:
                rows = [x for x in rows if x["status"] == args[2]]
                lim, off = int(args[3]), int(args[4])
            else:
                lim, off = int(args[2]), int(args[3])
            rows.sort(key=lambda x: x["created_at"], reverse=True)
            return rows[off : off + lim], "SELECT"

        if sql.startswith("UPDATE crypto_order SET status = 'CANCELLED', updated_at = NOW() WHERE id = $1 AND status = 'PENDING'"):
            o = next((x for x in self.db.tables["crypto_order"] if x["id"] == args[0] and x["status"] == "PENDING"), None)
            if o is None:
                return [], "UPDATE 0"
            o["status"] = "CANCELLED"
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_order SET status = 'CANCELLED', updated_at = NOW() WHERE id = $1 AND status = 'TRIGGERED'"):
            o = next((x for x in self.db.tables["crypto_order"] if x["id"] == args[0] and x["status"] == "TRIGGERED"), None)
            if o is None:
                return [], "UPDATE 0"
            o["status"] = "CANCELLED"
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_order SET status = 'TRIGGERED', trigger_price = $2"):
            o = next((x for x in self.db.tables["crypto_order"] if x["id"] == args[0] and x["status"] == "PENDING"), None)
            if o is None:
                return [], "UPDATE 0"
            o["status"] = "TRIGGERED"
            o["trigger_price"] = to_decimal(args[1])
            o["triggered_at"] = now
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_order SET status = 'FILLED', filled_price = $2"):
            o = next((x for x in self.db.tables["crypto_order"] if x["id"] == args[0] and x["status"] == "TRIGGERED"), None)
            if o is None:
                return [], "UPDATE 0"
            o["status"] = "FILLED"
            o["filled_price"] = to_decimal(args[1])
            o["filled_amount"] = to_decimal(args[2])
            o["commission"] = to_decimal(args[3])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE crypto_order SET status = 'CANCELLED', updated_at = NOW() WHERE user_id = $1 AND status IN ('PENDING', 'TRIGGERED')"):
            cnt = 0
            for o in self.db.tables["crypto_order"]:
                if o["user_id"] == args[0] and o["status"] in ("PENDING", "TRIGGERED"):
                    o["status"] = "CANCELLED"
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("DELETE FROM crypto_order WHERE user_id = $1"):
            before = len(self.db.tables["crypto_order"])
            self.db.tables["crypto_order"] = [x for x in self.db.tables["crypto_order"] if x["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['crypto_order'])}"

        if "FROM crypto_order WHERE user_id = $1 AND status = 'FILLED' GROUP BY symbol" in sql:
            totals: dict[str, Decimal] = {}
            for o in self.db.tables["crypto_order"]:
                if o["user_id"] == args[0] and o["status"] == "FILLED":
                    amt = to_decimal(o["filled_amount"] or 0)
                    comm = to_decimal(o["commission"] or 0)
                    delta = (amt - comm) if o["order_side"] == "SELL" else -(amt + comm)
                    totals[o["symbol"]] = totals.get(o["symbol"], _ZERO) + delta
            return [{"symbol": k, "amount": v} for k, v in totals.items()], "SELECT"

        if "FROM crypto_order WHERE order_side = 'BUY' AND status = 'FILLED' GROUP BY user_id" in sql:
            totals_u: dict[int, Decimal] = {}
            for o in self.db.tables["crypto_order"]:
                if o["order_side"] == "BUY" and o["status"] == "FILLED":
                    totals_u[o["user_id"]] = totals_u.get(o["user_id"], _ZERO) + to_decimal(o["filled_amount"] or 0) + to_decimal(o["commission"] or 0)
            return [{"user_id": k, "amount": v} for k, v in totals_u.items()], "SELECT"

        if "FROM crypto_order WHERE order_side = 'SELL' AND status = 'FILLED' GROUP BY user_id" in sql:
            totals_u = {}
            for o in self.db.tables["crypto_order"]:
                if o["order_side"] == "SELL" and o["status"] == "FILLED":
                    totals_u[o["user_id"]] = totals_u.get(o["user_id"], _ZERO) + to_decimal(o["filled_amount"] or 0) - to_decimal(o["commission"] or 0)
            return [{"user_id": k, "amount": v} for k, v in totals_u.items()], "SELECT"

        # ---------- Futures Position & Order ----------
        if sql.startswith("UPDATE futures_position SET margin = margin - $2, funding_fee_total = funding_fee_total + $2"):
            fp = next((x for x in self.db.tables["futures_position"] if x["id"] == args[0] and x["status"] == "OPEN" and x["margin"] >= to_decimal(args[1])), None)
            if fp is None:
                return [], "UPDATE 0"
            fee = to_decimal(args[1])
            fp["margin"] -= fee
            fp["funding_fee_total"] += fee
            return [{"margin": fp["margin"]}], "UPDATE 1"

        if sql.startswith("SELECT margin FROM futures_position WHERE id = $1 AND status = 'OPEN' FOR UPDATE"):
            fp = next((x for x in self.db.tables["futures_position"] if x["id"] == args[0] and x["status"] == "OPEN"), None)
            return ([{"margin": fp["margin"]}] if fp else []), "SELECT"

        if sql.startswith("UPDATE futures_position SET funding_fee_total = funding_fee_total + margin, margin = 0"):
            fp = next((x for x in self.db.tables["futures_position"] if x["id"] == args[0] and x["status"] == "OPEN" and x["margin"] > 0), None)
            if fp is None:
                return [], "UPDATE 0"
            fp["funding_fee_total"] += fp["margin"]
            fp["margin"] = _ZERO
            return [{"margin": _ZERO}], "UPDATE 1"

        if sql.startswith("SELECT EXISTS(SELECT 1 FROM futures_position WHERE user_id = $1 AND status = 'OPEN')"):
            ok = any(x["user_id"] == args[0] and x["status"] == "OPEN" for x in self.db.tables["futures_position"])
            return [{"exists": ok}], "SELECT 1"

        if sql.startswith("SELECT * FROM futures_position WHERE user_id = $1 AND status = 'OPEN'"):
            rows = [dict(x) for x in self.db.tables["futures_position"] if x["user_id"] == args[0] and x["status"] == "OPEN"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM futures_position WHERE status = 'OPEN'"):
            rows = [dict(x) for x in self.db.tables["futures_position"] if x["status"] == "OPEN"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT DISTINCT user_id FROM futures_position WHERE status = 'OPEN' AND margin_mode = 'CROSS'"):
            uids = sorted({x["user_id"] for x in self.db.tables["futures_position"] if x["status"] == "OPEN" and x.get("margin_mode") == "CROSS"})
            return [{"user_id": uid} for uid in uids], f"SELECT {len(uids)}"

        if sql.startswith("SELECT DISTINCT symbol FROM futures_position WHERE user_id = $1 AND status = 'OPEN' AND margin_mode = 'CROSS'"):
            syms = sorted({x["symbol"] for x in self.db.tables["futures_position"] if x["user_id"] == args[0] and x["status"] == "OPEN" and x.get("margin_mode") == "CROSS"})
            return [{"symbol": sym} for sym in syms], f"SELECT {len(syms)}"

        if sql.startswith("SELECT DISTINCT symbol FROM futures_position WHERE status = 'OPEN'"):
            syms = sorted({x["symbol"] for x in self.db.tables["futures_position"] if x["status"] == "OPEN"})
            return [{"symbol": sym} for sym in syms], f"SELECT {len(syms)}"

        if sql.startswith("SELECT * FROM futures_order WHERE status = 'PENDING' AND order_type = 'LIMIT'"):
            rows = [dict(x) for x in self.db.tables["futures_order"] if x["status"] == "PENDING" and x["order_type"] == "LIMIT"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("UPDATE futures_position SET status = $2, updated_at = NOW() WHERE user_id = $1 AND status = 'OPEN'"):
            cnt = 0
            for fp in self.db.tables["futures_position"]:
                if fp["user_id"] == args[0] and fp["status"] == "OPEN":
                    fp["status"] = args[1]
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("DELETE FROM futures_position WHERE user_id = $1"):
            before = len(self.db.tables["futures_position"])
            self.db.tables["futures_position"] = [x for x in self.db.tables["futures_position"] if x["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['futures_position'])}"

        if sql.startswith("SELECT user_id, COALESCE(SUM(funding_fee_total), 0) AS amount FROM futures_position GROUP BY user_id"):
            totals_u = {}
            for fp in self.db.tables["futures_position"]:
                totals_u[fp["user_id"]] = totals_u.get(fp["user_id"], _ZERO) + to_decimal(fp.get("funding_fee_total") or 0)
            return [{"user_id": k, "amount": v} for k, v in totals_u.items()], "SELECT"

        if sql.startswith("SELECT id, symbol, order_side FROM futures_order WHERE user_id = $1 AND status = 'PENDING'"):
            rows = [dict(x) for x in self.db.tables["futures_order"] if x["user_id"] == args[0] and x["status"] == "PENDING" and x["order_type"] == "LIMIT"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("UPDATE futures_order SET status = 'CANCELLED', cancel_reason = 'BANKRUPT'"):
            cnt = 0
            for fo in self.db.tables["futures_order"]:
                if fo["user_id"] == args[0] and fo["status"] in ("PENDING", "TRIGGERED", "PROCESSING"):
                    fo["status"] = "CANCELLED"
                    fo["cancel_reason"] = "BANKRUPT"
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("DELETE FROM futures_order WHERE user_id = $1"):
            before = len(self.db.tables["futures_order"])
            self.db.tables["futures_order"] = [x for x in self.db.tables["futures_order"] if x["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['futures_order'])}"

        if "FROM futures_order WHERE user_id = $1 AND status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED') GROUP BY symbol" in sql:
            totals_s: dict[str, Decimal] = {}
            for fo in self.db.tables["futures_order"]:
                if fo["user_id"] == args[0] and fo["status"] in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED"):
                    val = to_decimal(fo.get("realized_pnl") or 0) - to_decimal(fo.get("commission") or 0) - to_decimal(fo.get("liquidation_fee") or 0)
                    totals_s[fo["symbol"]] = totals_s.get(fo["symbol"], _ZERO) + val
            return [{"symbol": k, "amount": v} for k, v in totals_s.items()], "SELECT"

        if "FROM futures_order WHERE status IN ('FILLED', 'STOP_LOSS', 'TAKE_PROFIT', 'LIQUIDATED') GROUP BY user_id" in sql:
            totals_u = {}
            for fo in self.db.tables["futures_order"]:
                if fo["status"] in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED"):
                    val = to_decimal(fo.get("realized_pnl") or 0) - to_decimal(fo.get("commission") or 0) - to_decimal(fo.get("liquidation_fee") or 0)
                    totals_u[fo["user_id"]] = totals_u.get(fo["user_id"], _ZERO) + val
            return [{"user_id": k, "amount": v} for k, v in totals_u.items()], "SELECT"

        # ---------- Public Trades & Traded User IDs ----------
        if "SELECT user_id FROM crypto_order WHERE status = 'FILLED' UNION SELECT user_id FROM futures_order WHERE status = 'FILLED'" in sql:
            ids = {o["user_id"] for o in self.db.tables["crypto_order"] if o["status"] == "FILLED"}
            ids |= {o["user_id"] for o in self.db.tables["futures_order"] if o["status"] == "FILLED"}
            return [{"user_id": i} for i in sorted(ids)], f"SELECT {len(ids)}"

        if "(SELECT COUNT(*) FROM crypto_order WHERE user_id = $1 AND status = 'FILLED') +" in sql:
            c1 = sum(1 for o in self.db.tables["crypto_order"] if o["user_id"] == args[0] and o["status"] == "FILLED")
            c2 = sum(1 for o in self.db.tables["futures_order"] if o["user_id"] == args[0] and o["status"] == "FILLED")
            return [{"count": c1 + c2}], "SELECT 1"

        if "SELECT 'SPOT' AS kind" in sql and "UNION ALL" in sql:
            u_map = {u["id"]: u["username"] for u in self.db.tables["user"]}
            ai_by_sim = {
                int(t["sim_user_id"]): t
                for t in self.db.tables.get("ai_trader", [])
                if t.get("sim_user_id") is not None
            }
            combined: list[dict[str, Any]] = []
            for o in self.db.tables["crypto_order"]:
                if o["status"] == "FILLED" and o["user_id"] in u_map:
                    ai = ai_by_sim.get(int(o["user_id"]))
                    combined.append(
                        {
                            "kind": "SPOT",
                            "trade_id": o["id"],
                            "user_id": o["user_id"],
                            "username": u_map[o["user_id"]],
                            "trader_id": ai["id"] if ai is not None else None,
                            "trader_name": ai["name"] if ai is not None else None,
                            "symbol": o["symbol"],
                            "order_side": o["order_side"],
                            "quantity": o["quantity"],
                            "filled_price": o["filled_price"],
                            "filled_amount": o["filled_amount"],
                            "created_at": o["created_at"],
                        }
                    )
            for o in self.db.tables["futures_order"]:
                if o["status"] == "FILLED" and o["user_id"] in u_map:
                    ai = ai_by_sim.get(int(o["user_id"]))
                    combined.append(
                        {
                            "kind": "FUTURES",
                            "trade_id": o["id"],
                            "user_id": o["user_id"],
                            "username": u_map[o["user_id"]],
                            "trader_id": ai["id"] if ai is not None else None,
                            "trader_name": ai["name"] if ai is not None else None,
                            "symbol": o["symbol"],
                            "order_side": o["order_side"],
                            "quantity": o["quantity"],
                            "filled_price": o["filled_price"],
                            "filled_amount": o["filled_amount"],
                            "created_at": o["created_at"],
                        }
                    )
            if "WHERE t.user_id = $1" in sql:
                combined = [r for r in combined if r["user_id"] == args[0]]
                lim, off = int(args[1]), int(args[2])
                combined.sort(key=lambda r: (r["created_at"], r["kind"] != "SPOT", r["trade_id"]), reverse=True)
                return combined[off : off + lim], "SELECT"

            pidx = 0
            if "t.symbol = $" in sql:
                sym = args[pidx]
                pidx += 1
                combined = [r for r in combined if r["symbol"] == sym]
            if "t.kind = $" in sql:
                k = args[pidx]
                pidx += 1
                combined = [r for r in combined if r["kind"] == k]
            if "t.username LIKE 'quant-%'" in sql:
                combined = [r for r in combined if str(r["username"]).startswith("quant-")]
            elif "t.trader_id IS NOT NULL OR t.username LIKE 'ai_trader_t%'" in sql:
                combined = [
                    r
                    for r in combined
                    if r["trader_id"] is not None or str(r["username"]).startswith("ai_trader_t")
                ]
            elif "t.trader_id IS NULL AND t.username NOT LIKE 'quant-%'" in sql:
                combined = [
                    r
                    for r in combined
                    if r["trader_id"] is None
                    and not str(r["username"]).startswith("quant-")
                    and not str(r["username"]).startswith("ai_trader_t")
                ]
            if sql.startswith("SELECT COUNT(*)"):
                return [{"count": len(combined)}], "SELECT 1"
            lim, off = int(args[pidx]), int(args[pidx + 1])
            combined.sort(key=lambda r: (r["created_at"], -1 if r["kind"] == "SPOT" else -2, r["trade_id"]), reverse=True)
            return combined[off : off + lim], "SELECT"

        # ---------- Prediction Round & Bet ----------
        if sql.startswith("INSERT INTO prediction_round"):
            ws, sp = args[0], args[1]
            if any(r["window_start"] == ws for r in self.db.tables["prediction_round"]):
                return [], "INSERT 0 0"
            row = {
                "id": self.db.next_id("prediction_round"),
                "window_start": ws,
                "start_price": to_decimal(sp) if sp is not None else None,
                "end_price": None,
                "outcome": None,
                "status": "OPEN",
                "created_at": now,
                "updated_at": now,
            }
            self.db.tables["prediction_round"].append(row)
            return [dict(row)], "INSERT 0 1"

        if sql.startswith("SELECT * FROM prediction_round WHERE window_start = $1"):
            r = next((x for x in self.db.tables["prediction_round"] if x["window_start"] == args[0]), None)
            return ([dict(r)] if r else []), "SELECT"

        if sql.startswith("SELECT * FROM prediction_round WHERE id = $1"):
            r = next((x for x in self.db.tables["prediction_round"] if x["id"] == args[0]), None)
            return ([dict(r)] if r else []), "SELECT"

        if sql.startswith("SELECT COUNT(*) FROM prediction_round WHERE status = 'SETTLED'"):
            return [{"count": sum(1 for r in self.db.tables["prediction_round"] if r["status"] == "SETTLED")}], "SELECT 1"

        if sql.startswith("SELECT * FROM prediction_round WHERE status = 'SETTLED'"):
            rows = sorted((dict(r) for r in self.db.tables["prediction_round"] if r["status"] == "SETTLED"), key=lambda x: x["window_start"], reverse=True)
            lim, off = int(args[0]), int(args[1])
            return rows[off : off + lim], "SELECT"

        if sql.startswith("SELECT * FROM prediction_round WHERE status IN ('OPEN', 'LOCKED') AND window_start < $1"):
            rows = sorted((dict(r) for r in self.db.tables["prediction_round"] if r["status"] in ("OPEN", "LOCKED") and r["window_start"] < args[0]), key=lambda x: x["window_start"])
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("UPDATE prediction_round SET status = 'LOCKED'"):
            r = next((x for x in self.db.tables["prediction_round"] if x["window_start"] == args[0] and x["status"] == "OPEN"), None)
            if r is None:
                return [], "UPDATE 0"
            r["status"] = "LOCKED"
            return [], "UPDATE 1"

        if sql.startswith("UPDATE prediction_round SET start_price = $2, updated_at = NOW() WHERE window_start = $1 AND status = 'OPEN'"):
            r = next((x for x in self.db.tables["prediction_round"] if x["window_start"] == args[0] and x["status"] == "OPEN"), None)
            if r is None:
                return [], "UPDATE 0"
            r["start_price"] = to_decimal(args[1])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE prediction_round SET start_price = $2, updated_at = NOW() WHERE id = $1 AND start_price IS NULL"):
            r = next((x for x in self.db.tables["prediction_round"] if x["id"] == args[0] and x["start_price"] is None), None)
            if r is None:
                return [], "UPDATE 0"
            r["start_price"] = to_decimal(args[1])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE prediction_round SET status = 'SETTLED', end_price = $2, outcome = $3"):
            r = next((x for x in self.db.tables["prediction_round"] if x["id"] == args[0] and x["status"] == "LOCKED"), None)
            if r is None:
                return [], "UPDATE 0"
            r["status"] = "SETTLED"
            r["end_price"] = to_decimal(args[1])
            r["outcome"] = args[2]
            return [], "UPDATE 1"

        if sql.startswith("UPDATE prediction_round SET status = 'SETTLED', outcome = 'VOID'"):
            r = next((x for x in self.db.tables["prediction_round"] if x["id"] == args[0] and x["status"] == "LOCKED"), None)
            if r is None:
                return [], "UPDATE 0"
            r["status"] = "SETTLED"
            r["outcome"] = "VOID"
            return [], "UPDATE 1"

        if sql.startswith("INSERT INTO prediction_bet ( user_id, round_id, side, contracts, cost, buy_fee, avg_price, window_start, status )"):
            row = {
                "id": self.db.next_id("prediction_bet"),
                "user_id": args[0],
                "round_id": args[1],
                "side": args[2],
                "contracts": to_decimal(args[3]),
                "cost": to_decimal(args[4]),
                "buy_fee": to_decimal(args[5]),
                "avg_price": to_decimal(args[6]),
                "payout": None,
                "window_start": args[7],
                "status": "ACTIVE",
                "created_at": now,
                "updated_at": now,
            }
            self.db.tables["prediction_bet"].append(row)
            return [dict(row)], "INSERT 0 1"

        if sql.startswith("INSERT INTO prediction_bet ( user_id, round_id, side, contracts, cost, buy_fee, avg_price, payout, window_start, status )"):
            row = {
                "id": self.db.next_id("prediction_bet"),
                "user_id": args[0],
                "round_id": args[1],
                "side": args[2],
                "contracts": to_decimal(args[3]),
                "cost": to_decimal(args[4]),
                "buy_fee": to_decimal(args[5]),
                "avg_price": to_decimal(args[6]),
                "payout": to_decimal(args[7]),
                "window_start": args[8],
                "status": "SOLD",
                "created_at": now,
                "updated_at": now,
            }
            self.db.tables["prediction_bet"].append(row)
            return [dict(row)], "INSERT 0 1"

        if sql.startswith("SELECT * FROM prediction_bet WHERE id = $1"):
            b = next((x for x in self.db.tables["prediction_bet"] if x["id"] == args[0]), None)
            return ([dict(b)] if b else []), "SELECT"

        if sql.startswith("SELECT * FROM prediction_bet WHERE user_id = $1 AND status = 'ACTIVE'"):
            rows = [dict(x) for x in self.db.tables["prediction_bet"] if x["user_id"] == args[0] and x["status"] == "ACTIVE"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM prediction_bet WHERE status = 'ACTIVE'"):
            rows = [dict(x) for x in self.db.tables["prediction_bet"] if x["status"] == "ACTIVE"]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM prediction_bet WHERE round_id = $1 AND status = 'WON'"):
            rows = sorted((dict(x) for x in self.db.tables["prediction_bet"] if x["round_id"] == args[0] and x["status"] == "WON"), key=lambda x: x["id"])
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM prediction_bet WHERE round_id = $1 AND status = 'DRAW'"):
            rows = sorted((dict(x) for x in self.db.tables["prediction_bet"] if x["round_id"] == args[0] and x["status"] == "DRAW"), key=lambda x: x["id"])
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT COUNT(*) FROM prediction_bet WHERE round_id = $1 AND status = 'ACTIVE'"):
            return [{"count": sum(1 for x in self.db.tables["prediction_bet"] if x["round_id"] == args[0] and x["status"] == "ACTIVE")}], "SELECT 1"

        if sql.startswith("SELECT COUNT(*) FROM prediction_bet WHERE user_id = $1"):
            return [{"count": sum(1 for x in self.db.tables["prediction_bet"] if x["user_id"] == args[0])}], "SELECT 1"

        if sql.startswith("SELECT * FROM prediction_bet WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2 OFFSET $3"):
            rows = sorted((dict(x) for x in self.db.tables["prediction_bet"] if x["user_id"] == args[0]), key=lambda x: x["created_at"], reverse=True)
            return rows[int(args[2]) : int(args[2]) + int(args[1])], "SELECT"

        if sql.startswith("SELECT * FROM prediction_bet WHERE user_id = $1"):
            rows = [dict(x) for x in self.db.tables["prediction_bet"] if x["user_id"] == args[0]]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM prediction_bet ORDER BY created_at DESC LIMIT 20"):
            rows = sorted((dict(x) for x in self.db.tables["prediction_bet"]), key=lambda x: x["created_at"], reverse=True)[:20]
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("UPDATE prediction_bet SET status = 'SOLD', payout = $2"):
            b = next((x for x in self.db.tables["prediction_bet"] if x["id"] == args[0] and x["status"] == "ACTIVE"), None)
            if b is None:
                return [], "UPDATE 0"
            b["status"] = "SOLD"
            b["payout"] = to_decimal(args[1])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE prediction_bet SET contracts = contracts - $2, cost = cost - $3, buy_fee = buy_fee - $4"):
            b = next(
                (x for x in self.db.tables["prediction_bet"] if x["id"] == args[0] and x["status"] == "ACTIVE" and x["contracts"] >= to_decimal(args[1]) and x["cost"] >= to_decimal(args[2])),
                None,
            )
            if b is None:
                return [], "UPDATE 0"
            b["contracts"] -= to_decimal(args[1])
            b["cost"] -= to_decimal(args[2])
            b["buy_fee"] -= to_decimal(args[3])
            return [], "UPDATE 1"

        if sql.startswith("UPDATE prediction_bet SET status = 'WON', payout = contracts"):
            cnt = 0
            for b in self.db.tables["prediction_bet"]:
                if b["round_id"] == args[0] and b["side"] == args[1] and b["status"] == "ACTIVE":
                    b["status"] = "WON"
                    b["payout"] = b["contracts"]
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("UPDATE prediction_bet SET status = 'LOST', payout = 0"):
            cnt = 0
            for b in self.db.tables["prediction_bet"]:
                if b["round_id"] == args[0] and b["side"] == args[1] and b["status"] == "ACTIVE":
                    b["status"] = "LOST"
                    b["payout"] = _ZERO
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("UPDATE prediction_bet SET status = 'DRAW', payout = cost"):
            cnt = 0
            for b in self.db.tables["prediction_bet"]:
                if b["round_id"] == args[0] and b["status"] == "ACTIVE":
                    b["status"] = "DRAW"
                    b["payout"] = b["cost"]
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("UPDATE prediction_bet SET status = 'CANCELLED', payout = 0"):
            cnt = 0
            for b in self.db.tables["prediction_bet"]:
                if b["user_id"] == args[0] and b["status"] == "ACTIVE":
                    b["status"] = "CANCELLED"
                    b["payout"] = _ZERO
                    cnt += 1
            return [], f"UPDATE {cnt}"

        if sql.startswith("DELETE FROM prediction_bet WHERE user_id = $1"):
            before = len(self.db.tables["prediction_bet"])
            self.db.tables["prediction_bet"] = [x for x in self.db.tables["prediction_bet"] if x["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['prediction_bet'])}"

        if "COALESCE(SUM(COALESCE(payout, 0) - cost - buy_fee), 0) FROM prediction_bet WHERE user_id = $1" in sql:
            tot = sum(
                (to_decimal(b["payout"] or 0) - b["cost"] - b["buy_fee"] for b in self.db.tables["prediction_bet"] if b["user_id"] == args[0] and b["status"] in ("WON", "LOST", "DRAW", "SOLD", "CANCELLED")),
                _ZERO,
            )
            return [{"sum": tot}], "SELECT 1"

        if "COALESCE(SUM(COALESCE(payout, 0) - cost - buy_fee), 0) AS amount FROM prediction_bet" in sql:
            totals_u = {}
            for b in self.db.tables["prediction_bet"]:
                if b["status"] in ("WON", "LOST", "DRAW", "SOLD", "CANCELLED"):
                    totals_u[b["user_id"]] = totals_u.get(b["user_id"], _ZERO) + to_decimal(b["payout"] or 0) - b["cost"] - b["buy_fee"]
            return [{"user_id": k, "amount": v} for k, v in totals_u.items()], "SELECT"

        # ---------- User Asset Snapshot ----------
        if sql.startswith("INSERT INTO user_asset_snapshot"):
            uid, sdate = args[0], args[1]
            existing = next((s for s in self.db.tables["user_asset_snapshot"] if s["user_id"] == uid and s["snapshot_date"] == sdate), None)
            data = {
                "user_id": uid,
                "snapshot_date": sdate,
                "total_assets": to_decimal(args[2]),
                "profit": to_decimal(args[3]),
                "profit_pct": to_decimal(args[4]),
                "bstock_profit": to_decimal(args[5]),
                "crypto_profit": to_decimal(args[6]),
                "commodity_profit": to_decimal(args[7]),
                "prediction_profit": to_decimal(args[8]),
                "created_at": args[9],
            }
            if existing is None:
                data["id"] = self.db.next_id("user_asset_snapshot")
                self.db.tables["user_asset_snapshot"].append(data)
            else:
                existing.update(data)
            return [], "INSERT 0 1"

        if sql.startswith("SELECT * FROM user_asset_snapshot WHERE user_id = $1 AND snapshot_date = $2"):
            s = next((x for x in self.db.tables["user_asset_snapshot"] if x["user_id"] == args[0] and x["snapshot_date"] == args[1]), None)
            return ([dict(s)] if s else []), "SELECT"

        if sql.startswith("SELECT * FROM user_asset_snapshot WHERE user_id = $1 AND snapshot_date >= $2"):
            rows = sorted((dict(x) for x in self.db.tables["user_asset_snapshot"] if x["user_id"] == args[0] and x["snapshot_date"] >= args[1]), key=lambda x: x["snapshot_date"])
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("SELECT * FROM user_asset_snapshot WHERE user_id = $1 AND snapshot_date BETWEEN $2 AND $3"):
            rows = sorted((dict(x) for x in self.db.tables["user_asset_snapshot"] if x["user_id"] == args[0] and args[1] <= x["snapshot_date"] <= args[2]), key=lambda x: x["snapshot_date"])
            return rows, f"SELECT {len(rows)}"

        if sql.startswith("DELETE FROM user_asset_snapshot WHERE user_id = $1"):
            before = len(self.db.tables["user_asset_snapshot"])
            self.db.tables["user_asset_snapshot"] = [x for x in self.db.tables["user_asset_snapshot"] if x["user_id"] != args[0]]
            return [], f"DELETE {before - len(self.db.tables['user_asset_snapshot'])}"

        # ---------- Notifications ----------
        if sql.startswith("INSERT INTO notification (user_id, type, symbol, side, quantity, price, pnl, is_read)"):
            row = {
                "id": self.db.next_id("notification"),
                "user_id": args[0],
                "type": args[1],
                "symbol": args[2],
                "side": args[3],
                "quantity": args[4],
                "price": args[5],
                "pnl": args[6],
                "is_read": False,
                "created_at": now,
            }
            self.db.tables["notification"].append(row)
            return [{"id": row["id"]}], "INSERT 0 1"

        if "FROM notification WHERE user_id = $1 ORDER BY created_at DESC LIMIT 50" in sql:
            rows = [dict(n) for n in self.db.tables["notification"] if n["user_id"] == args[0]]
            rows.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
            return rows[:50], f"SELECT {len(rows[:50])}"

        if sql.startswith("SELECT COUNT(*) FROM notification WHERE user_id = $1 AND is_read = FALSE"):
            cnt = sum(1 for n in self.db.tables["notification"] if n["user_id"] == args[0] and not n["is_read"])
            return [{"count": cnt}], "SELECT 1"

        if sql.startswith("UPDATE notification SET is_read = TRUE WHERE user_id = $1 AND is_read = FALSE"):
            cnt = 0
            for n in self.db.tables["notification"]:
                if n["user_id"] == args[0] and not n["is_read"]:
                    n["is_read"] = True
                    cnt += 1
            return [], f"UPDATE {cnt}"

        # ---------- Position History ----------
        if sql.startswith("SELECT COUNT(*) FROM futures_position p WHERE p.user_id = $1 AND p.status IN ('CLOSED', 'LIQUIDATED')"):
            rows = [p for p in self.db.tables["futures_position"] if p["user_id"] == args[0] and p["status"] in ("CLOSED", "LIQUIDATED") and (args[1] is None or p["symbol"] == args[1])]
            return [{"count": len(rows)}], "SELECT 1"

        if "FROM futures_position p LEFT JOIN (" in sql:
            fps = [p for p in self.db.tables["futures_position"] if p["user_id"] == args[0] and p["status"] in ("CLOSED", "LIQUIDATED") and (args[1] is None or p["symbol"] == args[1])]
            fps.sort(key=lambda p: (p["updated_at"], p["id"]), reverse=True)
            lim, off = int(args[2]), int(args[3])
            out = []
            for p in fps[off : off + lim]:
                orders = [o for o in self.db.tables["futures_order"] if o["position_id"] == p["id"] and o["status"] in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED")]
                closed_qty = sum((o["quantity"] for o in orders if str(o["order_side"]).startswith("CLOSE")), _ZERO)
                close_amt = sum((to_decimal(o.get("filled_amount") or 0) for o in orders if str(o["order_side"]).startswith("CLOSE")), _ZERO)
                inv_margin = sum((to_decimal(o.get("margin_amount") or 0) for o in orders if not str(o["order_side"]).startswith("CLOSE")), _ZERO)
                comm = sum((to_decimal(o.get("commission") or 0) for o in orders), _ZERO)
                lfee = sum((to_decimal(o.get("liquidation_fee") or 0) for o in orders), _ZERO)
                net_pnl = sum((to_decimal(o.get("realized_pnl") or 0) - to_decimal(o.get("commission") or 0) - to_decimal(o.get("liquidation_fee") or 0) for o in orders), _ZERO)
                realized = net_pnl - to_decimal(p["funding_fee_total"])
                out.append(
                    {
                        "id": p["id"],
                        "symbol": p["symbol"],
                        "side": p["side"],
                        "margin_mode": p["margin_mode"],
                        "leverage": p["leverage"],
                        "status": p["status"],
                        "memo": p.get("memo"),
                        "entry_price": p["entry_price"],
                        "funding_fee_total": p["funding_fee_total"],
                        "opened_at": p["created_at"],
                        "closed_at": p["updated_at"],
                        "closed_qty": closed_qty,
                        "close_amount": close_amt,
                        "commission": comm,
                        "liquidation_fee": lfee,
                        "invested_margin": inv_margin,
                        "close_avg_price": round8(close_amt / closed_qty) if closed_qty > 0 else None,
                        "realized_pnl": realized,
                        "roi_pct": round2(realized / inv_margin * Decimal("100")) if inv_margin > 0 else None,
                    }
                )
            return out, f"SELECT {len(out)}"

        if "SELECT position_id, id AS order_id, order_side, order_type, status" in sql:
            pids = set(args[0])
            rows = [
                {
                    "position_id": o["position_id"],
                    "order_id": o["id"],
                    "order_side": o["order_side"],
                    "order_type": o["order_type"],
                    "status": o["status"],
                    "quantity": o["quantity"],
                    "price": o["filled_price"],
                    "amount": o["filled_amount"],
                    "commission": o["commission"],
                    "liquidation_fee": o.get("liquidation_fee"),
                    "realized_pnl": o.get("realized_pnl"),
                    "filled_at": o["updated_at"],
                }
                for o in self.db.tables["futures_order"]
                if o["position_id"] in pids and o["status"] in ("FILLED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATED")
            ]
            rows.sort(key=lambda r: (r["filled_at"], r["order_id"]))
            return rows, f"SELECT {len(rows)}"

        raise NotImplementedError(f"Unhandled SQL in FakeDatabase: {sql}")


def assert_ledger_sum_invariant(db: FakeDatabase, user_id: int) -> None:
    """Assert SUM(user_ledger.delta) == user.<col> across all 5 user wallet columns + running balance_after."""
    user = next(u for u in db.tables["user"] if u["id"] == user_id)
    wallet_to_col = {
        LedgerWallet.BALANCE.value: "balance",
        LedgerWallet.FROZEN.value: "frozen_balance",
        LedgerWallet.GAME.value: "game_balance",
        LedgerWallet.LOAN_PRINCIPAL.value: "margin_loan_principal",
        LedgerWallet.LOAN_INTEREST.value: "margin_interest_accrued",
    }
    rows = sorted(
        (r for r in db.tables["user_ledger"] if r["user_id"] == user_id),
        key=lambda r: r["id"],
    )
    running: dict[str, Decimal] = {w: _ZERO for w in wallet_to_col}
    for r in rows:
        w = r["wallet"]
        if w == LedgerWallet.POSITION_MARGIN.value:
            continue
        running[w] += to_decimal(r["delta"])
        assert running[w] == to_decimal(r["balance_after"]), (
            f"Running balance_after mismatch for user={user_id} wallet={w} row={r['id']}: "
            f"running={running[w]} vs balance_after={r['balance_after']}"
        )
    for w, col in wallet_to_col.items():
        assert running[w] == to_decimal(user[col]), (
            f"Ledger sum invariant violated for user={user_id} wallet={w}: "
            f"SUM(delta)={running[w]} != user.{col}={user[col]}"
        )

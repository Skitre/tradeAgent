"""Pytest fixtures for wiib_feed including ephemeral local redis-server and FakeWebSocket."""

from __future__ import annotations

import asyncio
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
import pytest_asyncio

from wiib_common.redis_client import RedisClient


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp(host: str, port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"Timed out waiting for {host}:{port}")


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    """Spawn an ephemeral local redis-server on 127.0.0.1 for real-Redis tests."""
    redis_bin = shutil.which("redis-server") or "/opt/homebrew/bin/redis-server"
    port = _find_free_port()
    proc = subprocess.Popen(
        [
            redis_bin,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--save",
            "",
            "--appendonly",
            "no",
            "--loglevel",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_tcp("127.0.0.1", port, timeout=5.0)
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest_asyncio.fixture
async def redis_client(redis_url: str) -> AsyncIterator[RedisClient]:
    """Connected RedisClient against real ephemeral redis-server, flushed per test."""
    client = RedisClient.from_url(redis_url)
    await client.raw.flushdb()
    try:
        yield client
    finally:
        await client.close()


class FakeWebSocket:
    """Async iterable fake WebSocket matching `websockets` ClientConnection surface."""

    _EOF = object()

    def __init__(self, url: str = "") -> None:
        self.url = url
        self.sent: list[str] = []
        self.closed: bool = False
        self._incoming: asyncio.Queue[Any] = asyncio.Queue()

    def push(self, msg: str | bytes) -> None:
        self._incoming.put_nowait(msg)

    def push_error(self, exc: Exception) -> None:
        self._incoming.put_nowait(exc)

    def finish(self) -> None:
        self._incoming.put_nowait(self._EOF)

    async def send(self, message: str) -> None:
        if self.closed:
            raise RuntimeError("socket closed")
        self.sent.append(message)

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._incoming.put_nowait(self._EOF)

    def __aiter__(self) -> FakeWebSocket:
        return self

    async def __anext__(self) -> Any:
        item = await self._incoming.get()
        if item is self._EOF:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item

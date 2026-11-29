"""Pytest fixtures including an ephemeral local redis-server for real-Redis integration tests."""

from __future__ import annotations

import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Iterator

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
    """Spawn a real local redis-server on an ephemeral port on 127.0.0.1."""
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
    """Connected RedisClient against real ephemeral redis-server, flushed before each test."""
    client = RedisClient.from_url(redis_url)
    await client.raw.flushdb()
    try:
        yield client
    finally:
        await client.close()

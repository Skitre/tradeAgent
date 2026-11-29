"""Realtime WebSocket Gateway (`/ws/quotes`) for `wiib_sim`.

Wire protocol matching `wiib-web/src/hooks/stompClient.ts`:
- Single-user local mode: every `/ws/quotes` connection is automatically bound to
  `DEFAULT_USER_ID = 1` so `/user/queue/notification` trade alerts always deliver.
- Client -> Server JSON frames:
  - `{"op": "sub", "dest": "..."}`
  - `{"op": "unsub", "dest": "..."}`
  - `{"op": "ping"}`
- Server -> Client JSON frames:
  - `{"dest": "<dest>", "body": "<json-string>"}`
  - `{"op": "pong"}`
- Enforces `max_connections` (default `10_000`), closing excess sockets with RFC 6455
  Policy Violation code `1008`.
- Automatically prunes dead sockets on send failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from wiib_common.auth import DEFAULT_USER_ID

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONNECTIONS: int = 10_000
WS_POLICY_VIOLATION_CODE: int = 1008
USER_DEST_PREFIX: str = "/user/"


def serialize_body(body: Any) -> str:
    """Serialize payload into the JSON string expected in `msg.body` by `wiib-web`."""
    if isinstance(body, str):
        return body
    if isinstance(body, BaseModel):
        return body.model_dump_json(by_alias=True)
    return json.dumps(body, default=str, ensure_ascii=False, separators=(",", ":"))


def build_frame(dest: str, body: Any) -> str:
    """Build exact wire frame `{"dest":"<dest>","body":"<json-string>"}`."""
    return json.dumps(
        {"dest": dest, "body": serialize_body(body)},
        ensure_ascii=False,
        separators=(",", ":"),
    )


class QuoteWsManager:
    """Manages active `/ws/quotes` connections, topic subscriber sets, and per-user sockets."""

    PONG_FRAME: str = '{"op":"pong"}'

    def __init__(self, *, max_connections: int = DEFAULT_MAX_CONNECTIONS) -> None:
        self.max_connections = max_connections
        self._connections: set[WebSocket] = set()
        self._conn_user: dict[WebSocket, int | None] = {}
        self._conn_subs: dict[WebSocket, set[str]] = {}
        self._dest_subs: dict[str, set[WebSocket]] = {}
        self._user_conns: dict[int, set[WebSocket]] = {}

    @property
    def connection_count(self) -> int:
        return len(self._connections)

    def subscriber_count(self, dest: str) -> int:
        subs = self._dest_subs.get(dest)
        return len(subs) if subs else 0

    def user_connection_count(self, user_id: int) -> int:
        conns = self._user_conns.get(user_id)
        return len(conns) if conns else 0

    def active_destinations(self) -> set[str]:
        return set(self._dest_subs.keys())

    def user_id_for(self, ws: WebSocket) -> int | None:
        return self._conn_user.get(ws)

    def register(self, ws: WebSocket, user_id: int | None = None) -> bool:
        """Register an accepted socket; returns False if max_connections would be exceeded."""
        if len(self._connections) >= self.max_connections:
            logger.warning("WebSocket connection limit reached: %d", self.max_connections)
            return False
        self._connections.add(ws)
        self._conn_user[ws] = user_id
        self._conn_subs[ws] = set()
        if user_id is not None:
            self._user_conns.setdefault(user_id, set()).add(ws)
        return True

    def disconnect(self, ws: WebSocket) -> None:
        """Remove socket from all connection, destination, and user tracking sets."""
        self._connections.discard(ws)
        user_id = self._conn_user.pop(ws, None)
        if user_id is not None:
            user_set = self._user_conns.get(user_id)
            if user_set is not None:
                user_set.discard(ws)
                if not user_set:
                    self._user_conns.pop(user_id, None)

        subs = self._conn_subs.pop(ws, None)
        if subs:
            for dest in subs:
                dest_set = self._dest_subs.get(dest)
                if dest_set is not None:
                    dest_set.discard(ws)
                    if not dest_set:
                        self._dest_subs.pop(dest, None)

    def subscribe(self, ws: WebSocket, dest: str) -> bool:
        """Subscribe socket to a destination.

        - Anonymous sockets CANNOT subscribe to `/user/**` destinations.
        - Authenticated `/user/**` subscriptions are acknowledged without entering the
          shared `_dest_subs` map (delivery is strictly routed via `_user_conns[user_id]`).
        """
        if ws not in self._connections or not dest or not dest.strip():
            return False
        clean_dest = dest.strip()
        if clean_dest.startswith(USER_DEST_PREFIX):
            # Only authenticated connections may subscribe to user-scoped destinations
            return self._conn_user.get(ws) is not None

        self._conn_subs[ws].add(clean_dest)
        self._dest_subs.setdefault(clean_dest, set()).add(ws)
        return True

    def unsubscribe(self, ws: WebSocket, dest: str) -> None:
        """Unsubscribe socket from a destination."""
        if not dest:
            return
        clean_dest = dest.strip()
        subs = self._conn_subs.get(ws)
        if subs is not None:
            subs.discard(clean_dest)
        dest_set = self._dest_subs.get(clean_dest)
        if dest_set is not None:
            dest_set.discard(ws)
            if not dest_set:
                self._dest_subs.pop(clean_dest, None)

    async def broadcast(self, dest: str, body: Any) -> int:
        """Broadcast `{"dest": dest, "body": "<json>"}` to all subscribers of `dest`.

        Returns the number of sockets delivered successfully; prunes dead sockets on error.
        """
        targets = list(self._dest_subs.get(dest, ()))
        if not targets:
            return 0
        frame = build_frame(dest, body)
        return await self._fanout(targets, frame)

    async def send_to_user(self, user_id: int, dest: str, body: Any) -> int:
        """Send point-to-point frame to all authenticated sockets bound to `user_id`.

        Returns the number of sockets delivered successfully; prunes dead sockets on error.
        """
        targets = list(self._user_conns.get(user_id, ()))
        if not targets:
            return 0
        frame = build_frame(dest, body)
        return await self._fanout(targets, frame)

    async def _fanout(self, targets: list[WebSocket], frame: str) -> int:
        results = await asyncio.gather(
            *(self._send_one(ws, frame) for ws in targets),
            return_exceptions=False,
        )
        delivered = 0
        for ws, ok in zip(targets, results, strict=True):
            if ok:
                delivered += 1
            else:
                self.disconnect(ws)
        return delivered

    @staticmethod
    async def _send_one(ws: WebSocket, frame: str) -> bool:
        try:
            await ws.send_text(frame)
            return True
        except Exception:
            return False

    async def handle_client_message(self, ws: WebSocket, raw: str) -> None:
        """Process one incoming client JSON frame (`sub`, `unsub`, `ping`)."""
        try:
            frame = json.loads(raw)
        except Exception:
            return
        if not isinstance(frame, dict):
            return
        op = frame.get("op")
        if op == "sub":
            dest = frame.get("dest")
            if isinstance(dest, str):
                self.subscribe(ws, dest)
        elif op == "unsub":
            dest = frame.get("dest")
            if isinstance(dest, str):
                self.unsubscribe(ws, dest)
        elif op == "ping":
            ok = await self._send_one(ws, self.PONG_FRAME)
            if not ok:
                self.disconnect(ws)


def create_ws_router(manager: QuoteWsManager) -> APIRouter:
    """Create FastAPI router exposing the `/ws/quotes` WebSocket gateway."""
    router = APIRouter(tags=["websocket"])

    @router.websocket("/ws/quotes")
    async def ws_quotes(ws: WebSocket) -> None:
        await ws.accept()
        if not manager.register(ws, user_id=DEFAULT_USER_ID):
            await ws.close(code=WS_POLICY_VIOLATION_CODE, reason="WebSocket connection limit exceeded")
            return
        try:
            while True:
                raw = await ws.receive_text()
                await manager.handle_client_message(ws, raw)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("WebSocket session ended with error: %s", exc)
        finally:
            manager.disconnect(ws)

    return router

"""Point-to-point unread notification push service over `/user/queue/notification`."""

from __future__ import annotations

import json
import logging

from wiib_common.db import Database
from wiib_sim.ws.gateway import QuoteWsManager

logger = logging.getLogger(__name__)


class NotificationPushService:
    """Pushes unread notification counts to all authenticated WebSocket connections for a user."""

    DESTINATION: str = "/user/queue/notification"

    def __init__(self, manager: QuoteWsManager, db: Database | None = None) -> None:
        self._manager = manager
        self._db = db

    async def push_unread(self, user_id: int, unread: int) -> int:
        """Send `{"dest": "/user/queue/notification", "body": "{\"unread\":N}"}` to `user_id`."""
        try:
            body = json.dumps({"unread": int(unread)}, separators=(",", ":"))
            return await self._manager.send_to_user(user_id, self.DESTINATION, body)
        except Exception as exc:
            logger.warning("[Notification] Failed to push unread count user_id=%d err=%s", user_id, exc)
            return 0

    async def push_unread_from_db(self, user_id: int) -> int:
        """Count unread rows in `notification` table and push to all active sockets for `user_id`."""
        if self._db is None:
            return 0
        try:
            count = await self._db.fetchval(
                "SELECT COUNT(*) FROM notification WHERE user_id = $1 AND is_read = FALSE",
                user_id,
            )
            return await self.push_unread(user_id, int(count or 0))
        except Exception as exc:
            logger.warning("[Notification] DB unread count/push failed user_id=%d err=%s", user_id, exc)
            return 0

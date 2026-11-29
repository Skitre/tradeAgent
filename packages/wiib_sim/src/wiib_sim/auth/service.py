"""Single-user local auth service (`DEFAULT_USER_ID = 1`) and internal user language lookup."""

from __future__ import annotations

from wiib_common.auth import DEFAULT_USER_ID
from wiib_common.schemas import UserDTO
from wiib_sim.social.valuation import UserService


class AuthService:
    """Single-user local auth service backing `/api/auth/current` and `/internal/user/{userId}/lang`."""

    def __init__(self, user_service: UserService) -> None:
        self.users = user_service

    async def ensure_admin_user(self) -> bool:
        """Idempotently ensure default local user `id=1` (`admin`, `local-admin`) exists."""
        return await self.users.ensure_admin_user()

    async def get_current_user(self, user_id: int = DEFAULT_USER_ID) -> UserDTO:
        """Return portfolio for `user_id`, ensuring `id=1` exists first when querying the default local user."""
        if user_id == DEFAULT_USER_ID and await self.users.get_by_id(DEFAULT_USER_ID) is None:
            await self.users.ensure_admin_user()
        return await self.users.get_user_portfolio(user_id)

    async def get_user_lang_raw(self, user_id: int) -> str:
        """Raw text for `GET /internal/user/{userId}/lang` (`"zh"`, `"en"`, or `""`)."""
        user = await self.users.get_by_id(user_id)
        if user is None or user.get("lang") is None:
            return ""
        return str(user["lang"])

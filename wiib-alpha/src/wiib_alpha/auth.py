"""单用户本地直通鉴权：始终作为管理员（userId=1）放行，不校验 satoken。"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

ADMIN_USER_ID = 1


class AuthError(RuntimeError):
    """token 失效/缺失 → 401（保留类型供路由/异常处理器兼容）"""


class Forbidden(RuntimeError):
    """非管理员 → 403（保留类型供路由/异常处理器兼容）"""


class UpstreamError(RuntimeError):
    """上游错误 → 502（保留类型供路由/异常处理器兼容）"""


@dataclass(frozen=True)
class Auth:
    user_id: int
    token: str
    lang: str


class Authenticator:
    def __init__(self, sim_base_url: str = "", client: httpx.AsyncClient | None = None):
        self._sim_base_url = sim_base_url
        self._client = client

    async def __call__(self, token: str | None = None, lang: str | None = None) -> Auth:
        return Auth(ADMIN_USER_ID, token or "", pick_lang(lang))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def pick_lang(raw: str | None) -> str:
    """只认 zh/en，其它一律按 zh"""
    return "en" if (raw or "").strip().lower().startswith("en") else "zh"

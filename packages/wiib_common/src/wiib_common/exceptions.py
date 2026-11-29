"""Business exceptions and FastAPI global exception handlers (HTTP 200 Result envelope)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from wiib_common.enums import AgentLang, ErrorCode
from wiib_common.i18n import MessageCatalog, RequestLang, get_message_catalog
from wiib_common.schemas import Result

logger = logging.getLogger(__name__)


class BizException(Exception):
    """Domain business exception rendered in the request's X-Lang by the global handler."""

    def __init__(
        self,
        code: ErrorCode | int,
        msg: str | None = None,
        args: tuple[Any, ...] = (),
        *,
        vars: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(code, ErrorCode):
            self.error_code: ErrorCode | None = code
            self.code: int = int(code.value)
        else:
            self.error_code = ErrorCode.of(int(code)) if msg is None else None
            self.code = int(code)
        self.msg = msg
        self.fmt_args = args
        self.fmt_vars = dict(vars) if vars else {}
        super().__init__(msg if msg is not None else (self.error_code.msg_key if self.error_code else str(self.code)))

    def render(self, catalog: MessageCatalog, lang: AgentLang | None = None) -> str:
        if self.msg is not None:
            text = self.msg
            if self.fmt_vars or self.fmt_args:
                try:
                    return text.format(*self.fmt_args, **self.fmt_vars)
                except Exception:
                    return text
            return text
        if self.error_code is not None:
            return catalog.get(self.error_code.msg_key, vars=self.fmt_vars, lang=lang, args=self.fmt_args)
        return catalog.get(ErrorCode.SYSTEM_ERROR.msg_key, lang=lang)


def _request_lang(request: Request) -> AgentLang:
    header = request.headers.get(RequestLang.HEADER)
    if header is not None:
        return AgentLang.of(header)
    return RequestLang.current()


def _result_response(code: int, msg: str) -> JSONResponse:
    body = Result.fail(code, msg).to_camel_dict()
    return JSONResponse(status_code=200, content=body)


def register_exception_handlers(app: FastAPI, catalog: MessageCatalog | None = None) -> None:
    """Register global exception handlers matching upstream GlobalExceptionHandler."""
    messages = catalog or get_message_catalog()

    @app.exception_handler(BizException)
    async def handle_biz_exception(request: Request, exc: BizException) -> JSONResponse:
        rendered = exc.render(messages, lang=_request_lang(request))
        logger.warning("BizException code=%d msg=%s", exc.code, rendered)
        return _result_response(exc.code, rendered)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path"))
            msg = err.get("msg", "")
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(parts) if parts else messages.get("error.request.validationFailed", lang=_request_lang(request))
        logger.warning("Validation error: %s", detail)
        return _result_response(ErrorCode.PARAM_ERROR.code, detail)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse | PlainTextResponse:
        path = request.url.path
        lang = _request_lang(request)
        # Preserve HTTP status codes for internal auth (401) and service unavailable (503)
        if exc.status_code == 401 and path.startswith("/internal/"):
            return PlainTextResponse(status_code=401, content=str(exc.detail or "internal api unauthorized"))
        if exc.status_code == 503:
            headers = dict(exc.headers or {})
            headers.setdefault("Retry-After", "1")
            return PlainTextResponse(status_code=503, content=str(exc.detail or ""), headers=headers)
        if exc.status_code == 404:
            return _result_response(ErrorCode.NOT_FOUND.code, messages.get(ErrorCode.NOT_FOUND.msg_key, lang=lang))
        if exc.status_code == 403:
            return _result_response(ErrorCode.FORBIDDEN.code, messages.get(ErrorCode.FORBIDDEN.msg_key, lang=lang))
        if exc.status_code == 401:
            return _result_response(ErrorCode.UNAUTHORIZED.code, messages.get(ErrorCode.UNAUTHORIZED.msg_key, lang=lang))
        return _result_response(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def handle_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        lang = _request_lang(request)
        logger.exception("Unhandled exception", exc_info=exc)
        return _result_response(ErrorCode.SYSTEM_ERROR.code, messages.get(ErrorCode.SYSTEM_ERROR.msg_key, lang=lang))

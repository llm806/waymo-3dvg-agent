"""HTTP request correlation, timing and access-log policy."""

import logging
import re
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

from app.infrastructure.diagnostics import diagnostic_event


class _RoutineAccessFilter(logging.Filter):
    """Keep successful workbench polling and preview cache hits out of access logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (record.levelno != logging.INFO or record.msg != '%s - "%s %s HTTP/%s" %d'
                or not isinstance(record.args, tuple) or len(record.args) != 5):
            return True
        _, method, target, _, status = record.args
        if method != 'GET' or not isinstance(target, str):
            return True
        path, _, query = target.partition('?')
        if status == 304:
            return not (query == 'preview_only=true'
                        and re.fullmatch(r'/api/evidence/[a-f0-9]{24}/inspection', path))
        if status != 200:
            return True
        if path in {'/api/batches', '/api/system/status'}:
            return False
        if re.fullmatch(r'/api/batches/[a-f0-9]{24}/progress', path):
            return False
        return not (query == 'compact=true' and re.fullmatch(r'/api/batches/[a-f0-9]{24}', path))


@contextmanager
def quiet_routine_access():
    logger = logging.getLogger('uvicorn.access')
    access_filter = _RoutineAccessFilter()
    logger.addFilter(access_filter)
    try:
        yield
    finally:
        logger.removeFilter(access_filter)


def _request_log_fields(request: Request) -> dict[str, str | None]:
    fields = {
        'request_id': getattr(request.state, 'request_id', None),
        'method': request.method,
        'path': getattr(request.scope.get('route'), 'path', request.url.path),
    }
    for key in ('job_id', 'run_id'):
        value = request.path_params.get(key)
        if isinstance(value, str) and re.fullmatch(r'[a-f0-9]{24}', value):
            fields[key] = value
    return fields


async def _log_request(request: Request, call_next: RequestResponseEndpoint, *, log_root: Path) -> Response:
    is_api = request.url.path.startswith('/api/')
    if is_api:
        request.state.request_id = uuid4().hex
    started = time.monotonic()
    try:
        response = await call_next(request)
    except Exception as exc:
        diagnostic_event(log_root, "request_failed", level="ERROR", exception=exc,
                         status=500, elapsed_seconds=round(time.monotonic() - started, 3),
                         **_request_log_fields(request))
        raise
    if not is_api:
        return response
    response.headers['X-Request-ID'] = request.state.request_id
    # Measure time to response headers.
    elapsed = time.monotonic() - started
    slow_read = request.method == 'GET' and elapsed >= 1.0
    status = response.status_code
    if request.method != 'GET' or status >= 400 or slow_read:
        level = 'ERROR' if status >= 500 else 'WARNING' if status >= 400 else 'INFO'
        diagnostic_event(log_root, "api_request", level=level, status=status,
                         elapsed_seconds=round(elapsed, 3), slow_read=slow_read, **_request_log_fields(request))
    return response


async def _internal_server_error(request: Request, _exc: Exception) -> PlainTextResponse:
    # Starlette builds the unhandled 500 outside the request middleware.
    request_id = getattr(request.state, 'request_id', None)
    headers = {'X-Request-ID': request_id} if request_id else None
    return PlainTextResponse('Internal Server Error', status_code=500, headers=headers)


def install_http_diagnostics(app: Starlette, log_root: Path) -> None:
    """Attach middleware and the request ID header for unhandled errors."""
    app.add_middleware(BaseHTTPMiddleware, dispatch=partial(_log_request, log_root=log_root))
    app.add_exception_handler(Exception, _internal_server_error)


def log_request_error(log_root: Path, request: Request, event: str, exception: Exception) -> None:
    diagnostic_event(log_root, event, level="ERROR", exception=exception, **_request_log_fields(request))

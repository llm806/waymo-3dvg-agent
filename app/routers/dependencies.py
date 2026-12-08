"""Shared HTTP request and response helpers."""
import re
from gzip import compress
from typing import Annotated, Literal
from urllib.parse import urlparse

from fastapi import HTTPException, Path, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict

Id = Annotated[str, Path(pattern=r"^[0-9a-f]{24}$")]

class Control(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: Literal["pause", "stop", "resume"]


def mutation_origin(request):
    origin = request.headers.get("origin")
    if origin:
        host = urlparse(origin).hostname
        local = {"127.0.0.1", "localhost", "::1"}
        if host != request.url.hostname and not (host in local and request.url.hostname in local):
            raise HTTPException(403, "Cross-origin annotation control rejected")


def accepts_gzip(request: Request) -> bool:
    for value in request.headers.get('accept-encoding', '').split(','):
        accepted = re.fullmatch(
            r'gzip(?:\s*;\s*q\s*=\s*(0(?:\.\d{0,3})?|1(?:\.0{0,3})?))?', value.strip(), re.I
        )
        if accepted and (accepted[1] is None or float(accepted[1]) > 0):
            return True
    return False


def compact_json_response(request: Request, value: dict) -> Response:
    headers = {'Cache-Control': 'no-store', 'Vary': 'Accept-Encoding'}
    response = JSONResponse(value, headers=headers)
    if len(response.body) < 1024 or not accepts_gzip(request):
        return response
    return Response(
        compress(response.body, compresslevel=1, mtime=0),
        media_type=response.media_type,
        headers={**headers, 'Content-Encoding': 'gzip'},
    )


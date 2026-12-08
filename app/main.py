from pathlib import Path
from contextlib import asynccontextmanager
import asyncio
import json
import logging
import shutil
import sqlite3
import os
import subprocess

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from app.routers import annotations, datasets, evidence, console, batches, research, system
from app.agent.console import ConsoleRunner
from app.agent.batch import BatchService, method_fingerprint
from app.quality.research import ResearchStore
from app.infrastructure.storage import RunStoreUnavailable
from app.infrastructure.diagnostics import diagnostic_event
from app.infrastructure.http_diagnostics import (
    install_http_diagnostics, log_request_error, quiet_routine_access,
)
from app.routers.samples import router as sample_review_router
from app.datasets.export_jobs import ExportJobs
from app.infrastructure.deletion_operations import DeletionOperations

LOG_ROOT = Path(__file__).resolve().parents[1] / "runtime" / "annotation"
LOADED_METHOD_SHA256 = method_fingerprint()
logger = logging.getLogger("uvicorn.error")


def start_public_tunnel() -> subprocess.Popen | None:
    url = os.getenv("WAYMO_NGROK_URL", "").strip()
    if not url:
        return None
    ngrok = shutil.which("ngrok")
    if ngrok is None:
        logger.warning("Public tunnel unavailable: ngrok was not found on PATH")
        return None
    try:
        process = subprocess.Popen(
            [ngrok, "http", "127.0.0.1:8000", "--url", url,
             "--inspect=false", "--log=stderr", "--log-level=warn"],
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError as exc:
        logger.warning("Could not start the ngrok tunnel: %s", exc)
        return None
    logger.info("Started ngrok for %s", url)
    return process


async def recover_batches(service, exports):
    while True:
        try:
            exports.expire()
            await asyncio.to_thread(service.recover_running)
        except Exception as exc:
            diagnostic_event(LOG_ROOT, 'batch_recovery_failed', level='ERROR', exception=exc)
        await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    app.state.console = ConsoleRunner()
    app.state.batches = BatchService(app.state.console)
    app.state.batches.loaded_method_sha256 = LOADED_METHOD_SHA256
    app.state.batches.recover_deletions()
    app.state.research = ResearchStore(app.state.console.store)
    from app.quality.paper_study import PaperStudyStore
    app.state.paper_studies = PaperStudyStore(app.state.console.store,Path(__file__).resolve().parents[1])
    app.state.exports = ExportJobs(app.state.batches, Path(__file__).resolve().parents[1])
    app.state.deletions = DeletionOperations(app.state.batches)
    diagnostic_event(LOG_ROOT, "service_started", pid=os.getpid())
    recovery = asyncio.create_task(recover_batches(app.state.batches, app.state.exports))
    tunnel = start_public_tunnel()
    try:
        with quiet_routine_access():
            yield
    finally:
        recovery.cancel()
        if tunnel is not None:
            tunnel.terminate()
            await asyncio.to_thread(tunnel.wait)
        try:
            await recovery
        except asyncio.CancelledError:
            pass
        await asyncio.to_thread(app.state.exports.close)
        await asyncio.to_thread(app.state.deletions.close)
        app.state.batches.close()
        await asyncio.to_thread(app.state.console.close)
        diagnostic_event(LOG_ROOT, "service_stopped", pid=os.getpid())

app = FastAPI(title="Waymo 3DVG Agent", version="0.1.0", lifespan=lifespan,
              description="Evidence-grounded annotation for 3D visual grounding research.")
app.include_router(datasets.router)
app.include_router(evidence.router)
app.include_router(annotations.router)
app.include_router(console.router)
app.include_router(batches.router)
app.include_router(sample_review_router)
app.include_router(research.router)
app.include_router(system.router)


install_http_diagnostics(app, LOG_ROOT)


@app.exception_handler(RunStoreUnavailable)
async def store_unavailable(request, exc):
    log_request_error(LOG_ROOT, request, "store_unavailable", exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(json.JSONDecodeError)
async def corrupt_artifact(request, exc):
    log_request_error(LOG_ROOT, request, "artifact_json_invalid", exc)
    return JSONResponse(status_code=409,content={'detail':'已保存的 JSON 数据不完整或损坏，已停止读取；请检查本地记录，不会将其当作有效结果。','code':'artifact_json_invalid'})


@app.exception_handler(sqlite3.Error)
async def database_unavailable(request, exc):
    log_request_error(LOG_ROOT, request, "database_unavailable", exc)
    return JSONResponse(status_code=503,content={'detail':'运行数据库暂时无法读取，请检查本地服务与数据库。','code':'run_database_unavailable'})


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "stage": "annotation-and-independent-audit; quality-calibration-pending", "version": app.version, "workspace_id":system.workspace_id(),
            'loaded_method_sha256': LOADED_METHOD_SHA256, 'disk_method_sha256': method_fingerprint()}


frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

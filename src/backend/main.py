"""Entry point FastAPI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from backend.api import router
from backend.deps import get_db_engine
from backend.rtsp_monitor import router as monitor_router
from backend.rtsp_monitor import startup_autostart_streams
from backend.settings import settings
from backend.vehicle_video_demo import router as demo_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    eng = get_db_engine()
    logger.info("Database ready: %s", settings.database_url)
    app.state.engine = eng
    startup_autostart_streams(app)
    yield


app = FastAPI(title="Deteksi Truk PSSI", version="0.1.0", lifespan=lifespan)
app.include_router(router)
app.include_router(demo_router)
app.include_router(monitor_router)


@app.get("/", response_class=JSONResponse)
def root():
    """Halaman awal ringkas agar akses browser ke `/` tidak 404."""
    return {
        "service": app.title,
        "version": app.version,
        "docs": "/docs",
        "redoc": "/redoc",
        "openapi": "/openapi.json",
        "health": "/health",
        "demo_vehicle_video": "/demo/vehicle",
        "monitor_rtsp": "/monitor",
        "monitor_rtsp_mjpeg": "/api/v1/monitor/streams/{id}/mjpeg",
        "api": {
            "events_ingest": "POST /api/v1/events/ingest",
            "events_list": "GET /api/v1/events",
            "whitelist_sync": "POST /api/v1/whitelist/sync",
            "whitelist_lookup": "GET /api/v1/whitelist/lookup?plate=...",
            "cameras": "GET /api/v1/cameras",
        },
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Browser meminta favicon secara otomatis; hindari spam 404 di log."""
    return Response(status_code=204)


@app.get("/health")
def health():
    return {"status": "ok"}

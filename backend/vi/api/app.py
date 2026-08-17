"""FastAPI application."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from vi import __version__
from vi.api.routes import router
from vi.config import get_settings
from vi.replay import channel, shutdown
from vi.store.db import dispose, init_db

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    get_settings().ensure_dirs()
    await init_db()
    yield
    await shutdown()
    await dispose()


app = FastAPI(
    title="Visual Inspection with Selective Automation",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    # Vite dev server. Tightened for anything beyond local development.
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/api/health")
async def health() -> dict:
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        "device": s.resolve_device(),
        "data_root": str(s.data_root),
        "artifact_root": str(s.artifact_root),
    }


@app.websocket("/ws/runs/{run_id}")
async def run_socket(websocket: WebSocket, run_id: int) -> None:
    """Stream unit decisions for a run.

    A heartbeat every 15s of silence keeps intermediaries from reaping an idle socket
    during a slow replay, and lets the client distinguish "nothing happening" from
    "connection dead" -- which the Line Monitor shows differently.
    """
    await websocket.accept()
    ch = channel(run_id)
    queue = ch.subscribe()
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=15.0)
            except TimeoutError:
                await websocket.send_json({"type": "heartbeat", "run_id": run_id})
                continue
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        ch.unsubscribe(queue)
        with contextlib.suppress(RuntimeError):
            await websocket.close()

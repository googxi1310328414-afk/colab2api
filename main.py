"""Colab2API — FastAPI entrypoint serving OpenAI /v1/*, Gemini /v1beta/*, MCP /mcp, Admin API, and Web Console."""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from colab2api import BASE_DIR
from colab2api.admin_auth import (
    AdminAuthMiddleware,
    DynamicCORSMiddleware,
    ensure_env_admin_password,
)
from colab2api.db import get_db, init_db
from colab2api.router import get_router
from colab2api.routes_admin import admin_router, media_router
from colab2api.routes_openai import router as openai_router
from colab2api.routes_protocols import router as protocols_router

APP_VERSION = "3.0.0"

WEB_DIR = BASE_DIR / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_default_host() -> str:
    explicit = (os.environ.get("COLAB2API_HOST") or os.environ.get("HOST") or "").strip()
    if explicit:
        return explicit
    env_mode = (os.environ.get("COLAB2API_ENV") or "").strip().lower()
    if env_mode in ("production", "prod", "server", "docker"):
        return "0.0.0.0"
    return "127.0.0.1"


def _resolve_default_port() -> int:
    raw = (os.environ.get("COLAB2API_PORT") or os.environ.get("PORT") or "7860").strip()
    try:
        return int(raw)
    except ValueError:
        return 7860


def create_app(
    *,
    db_path: Optional[Path] = None,
    auto_seed: bool = True,
    detect_cli: bool = True,
    start_background_loops: bool = True,
) -> FastAPI:
    """Create and configure the Colab2API FastAPI application."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if db_path is not None:
            init_db(db_path=db_path, auto_seed=auto_seed, detect_cli=detect_cli)
        else:
            db = get_db()
            if auto_seed:
                db.seed_defaults(detect_cli=detect_cli)

        try:
            ensure_env_admin_password()
        except Exception:
            pass

        if detect_cli:
            try:
                from colab2api.colab_manager import get_colab_manager

                await asyncio.to_thread(get_colab_manager().ensure_default_keyring_vaulted)
            except Exception:
                pass

        gw_router = get_router()
        idle_task: Optional[asyncio.Task] = None
        proxy_refresh_task: Optional[asyncio.Task] = None
        account_sync_task: Optional[asyncio.Task] = None
        if start_background_loops:
            # Starts health_check_loop, task_queue_loop, and periodic cu_metrics_loop
            gw_router.start_background_tasks(
                include_task_queue=True,
                include_cu_sampler=True,
            )
            try:
                from colab2api.colab_manager import get_colab_manager

                mgr = get_colab_manager()
                if hasattr(mgr, "idle_watchdog_loop"):
                    idle_task = asyncio.create_task(mgr.idle_watchdog_loop())
                if hasattr(mgr, "proxy_token_refresh_loop"):
                    proxy_refresh_task = asyncio.create_task(mgr.proxy_token_refresh_loop())
                if hasattr(mgr, "account_sync_loop"):
                    account_sync_task = asyncio.create_task(mgr.account_sync_loop())
            except Exception:
                idle_task = None
                proxy_refresh_task = None
                account_sync_task = None
        try:
            yield
        finally:
            await gw_router.stop_background_tasks()
            for bg_task in (idle_task, proxy_refresh_task, account_sync_task):
                if bg_task and not bg_task.done():
                    bg_task.cancel()
                    try:
                        await bg_task
                    except BaseException:
                        pass

    application = FastAPI(
        title="Colab2API — Multi-Protocol GPU Pool & AI Gateway",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    application.state.playground_token = secrets.token_urlsafe(32)

    # AdminAuthMiddleware runs inside DynamicCORSMiddleware so 401s still carry proper CORS headers
    application.add_middleware(AdminAuthMiddleware)
    application.add_middleware(DynamicCORSMiddleware)

    application.include_router(openai_router)
    application.include_router(protocols_router)
    application.include_router(admin_router)
    application.include_router(media_router)
    application.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")

    @application.get("/health")
    async def health():
        return {"status": "ok", "version": APP_VERSION}

    @application.get("/", response_class=HTMLResponse)
    async def index():
        index_html = WEB_DIR / "index.html"
        if index_html.exists():
            return HTMLResponse(index_html.read_text(encoding="utf-8"))
        return JSONResponse(
            {
                "name": "Colab2API",
                "version": APP_VERSION,
                "status": "ok",
                "docs": "/docs",
                "message": "Web console (web/index.html) is not yet available.",
            }
        )

    return application


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab2API Gateway Server")
    parser.add_argument("--host", default=_resolve_default_host())
    parser.add_argument("--port", type=int, default=_resolve_default_port())
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    import uvicorn

    print(f"Colab2API v{APP_VERSION} -> http://{args.host}:{args.port}")
    uvicorn.run(
        "main:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()

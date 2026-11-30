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

from colab2api import BASE_DIR, __version__
from colab2api.admin_auth import (
    AdminAuthMiddleware,
    DynamicCORSMiddleware,
    TrustedHostGuardMiddleware,
    ensure_admin_auth_for_exposed_bind,
    ensure_env_admin_password,
    insecure_no_admin_auth,
    is_admin_auth_enabled,
    is_exposed_deployment,
)
from colab2api.db import get_db, init_db
from colab2api.router import get_router
from colab2api.routes_admin import admin_router, media_router
from colab2api.routes_openai import router as openai_router
from colab2api.routes_protocols import router as protocols_router

APP_VERSION = __version__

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


def _print_generated_admin_password(password: str) -> None:
    """Show a startup-generated admin password exactly once (only its scrypt hash is stored)."""
    rule = "=" * 72
    print(
        "\n".join(
            [
                rule,
                "[Colab2API] This gateway is reachable beyond loopback and no admin password was set,",
                "[Colab2API] so the admin console has been locked with a generated password:",
                "",
                f"    {password}",
                "",
                "[Colab2API] It is shown only this once. Change it in the console (Logs & Settings), or set",
                "[Colab2API] COLAB2API_ADMIN_PASSWORD and restart (the variable always overrides it).",
                "[Colab2API] 网关监听在非回环地址且未设置管理员密码，已自动生成上面的密码（仅显示这一次）。",
                rule,
            ]
        ),
        flush=True,
    )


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

        # Secure default: never serve a password-less admin API beyond loopback. Errors propagate so an
        # exposed gateway fails closed instead of starting unprotected.
        generated_password = ensure_admin_auth_for_exposed_bind()
        if generated_password:
            _print_generated_admin_password(generated_password)
        elif is_exposed_deployment() and insecure_no_admin_auth() and not is_admin_auth_enabled():
            print(
                "[Colab2API] WARNING: COLAB2API_INSECURE_NO_ADMIN_AUTH=1 - the admin API answers every client "
                "that can reach this port without a password. Only use this behind an external auth gate.",
                flush=True,
            )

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

    # AdminAuthMiddleware runs inside DynamicCORSMiddleware so 401s still carry proper CORS headers;
    # the optional COLAB2API_ALLOWED_HOSTS guard is outermost and rejects unknown Host headers first.
    application.add_middleware(AdminAuthMiddleware)
    application.add_middleware(DynamicCORSMiddleware)
    application.add_middleware(TrustedHostGuardMiddleware)

    application.include_router(openai_router)
    application.include_router(protocols_router)
    application.include_router(admin_router)
    application.include_router(media_router)
    class _RevalidatingStaticFiles(StaticFiles):
        async def get_response(self, path: str, scope):
            resp = await super().get_response(path, scope)
            resp.headers["Cache-Control"] = "no-cache"
            return resp

    application.mount("/web", _RevalidatingStaticFiles(directory=str(WEB_DIR)), name="web")

    @application.get("/health")
    async def health():
        return {"status": "ok", "version": APP_VERSION}

    @application.get("/", response_class=HTMLResponse)
    async def index():
        index_html = WEB_DIR / "index.html"
        if index_html.exists():
            return HTMLResponse(
                index_html.read_text(encoding="utf-8"),
                headers={"Cache-Control": "no-cache"},
            )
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
    # The secure-default checks (generated admin password, strict CORS) read the bind address from
    # the environment, so make the effective --host visible to them (also for --reload workers).
    os.environ["COLAB2API_HOST"] = args.host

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

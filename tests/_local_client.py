"""Test helper: a TestClient whose requests look like they come from a browser on the gateway host.

Without an admin password the admin API only answers direct local requests (loopback peer and a
loopback Host header). Starlette's default TestClient peer ("testclient") and Host ("testserver") are
neither, so tests that exercise the password-less local mode use this wrapper instead. It rewrites the
ASGI peer address rather than relying on `TestClient(client=...)`, which older Starlette lacks.
"""

from __future__ import annotations

from typing import Any, Tuple

from fastapi.testclient import TestClient

LOCAL_PEER: Tuple[str, int] = ("127.0.0.1", 50000)


def local_test_client(app: Any, *, peer: Tuple[str, int] = LOCAL_PEER, **kwargs: Any) -> TestClient:
    async def _with_peer(scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            scope = dict(scope)
            scope["client"] = peer
        await app(scope, receive, send)

    kwargs.setdefault("base_url", "http://127.0.0.1")
    return TestClient(_with_peer, **kwargs)

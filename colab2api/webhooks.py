"""Async non-blocking outbound webhook dispatcher (Feishu, Slack, Discord, Generic JSON)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from colab2api.comfy_client import make_httpx_client
from colab2api.db import Database, get_db, utc_now_iso
from colab2api.schemas import WebhookRecord

logger = logging.getLogger(__name__)

WEBHOOK_EVENTS: Tuple[str, ...] = (
    "deploy_succeeded",
    "deploy_failed",
    "node_offline",
    "circuit_open",
    "low_cu_balance",
    "orphan_detected",
    "auto_idle_stopped",
    "task_failed",
)

_SEVERITY_BY_EVENT: Dict[str, str] = {
    "deploy_succeeded": "success",
    "deploy_failed": "error",
    "node_offline": "error",
    "circuit_open": "error",
    "task_failed": "error",
    "low_cu_balance": "warning",
    "orphan_detected": "warning",
    "auto_idle_stopped": "warning",
    "test": "info",
}

_FEISHU_COLORS: Dict[str, str] = {
    "success": "green",
    "error": "red",
    "warning": "orange",
    "info": "blue",
}

_DISCORD_COLORS: Dict[str, int] = {
    "success": 0x16A34A,
    "error": 0xDC2626,
    "warning": 0xD97706,
    "info": 0x2563EB,
}


def _event_severity(event_type: str) -> str:
    return _SEVERITY_BY_EVENT.get((event_type or "").strip().lower(), "info")


def _format_iso_ts(timestamp: Optional[Union[int, float]] = None) -> str:
    if timestamp is None:
        return utc_now_iso()
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_feishu_sign(secret: str, timestamp: Union[int, str]) -> str:
    """Compute Feishu custom-bot HMAC-SHA256 signature (`timestamp + '\\n' + secret`)."""
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def compute_hmac_sha256_hex(secret: str, body_bytes: bytes) -> str:
    """Compute standard hex HMAC-SHA256 digest over raw JSON payload bytes."""
    return hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()


def _serialize_json_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _details_lines(details: Optional[Dict[str, Any]]) -> List[Tuple[str, str]]:
    if not details:
        return []
    out: List[Tuple[str, str]] = []
    for k, v in details.items():
        if v is None:
            continue
        if isinstance(v, (dict, list)):
            sval = json.dumps(v, ensure_ascii=False)
        else:
            sval = str(v)
        if len(sval) > 500:
            sval = sval[:497] + "..."
        out.append((str(k), sval))
    return out


# ---------------------------------------------------------------------------
# Pure Provider Payload Builders (directly unit-testable)
# ---------------------------------------------------------------------------


def build_feishu_payload(
    event_type: str,
    title: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    secret: Optional[str] = None,
    timestamp: Optional[int] = None,
) -> Tuple[Dict[str, Any], bytes, Dict[str, str]]:
    """Build Feishu interactive card webhook JSON (plus optional HMAC-SHA256 timestamp/sign)."""
    sev = _event_severity(event_type)
    color = _FEISHU_COLORS.get(sev, "blue")
    ts_int = int(time.time() if timestamp is None else timestamp)
    iso_ts = _format_iso_ts(ts_int)

    detail_pairs = _details_lines(details)
    md_lines = [f"**Event:** `{event_type}`", f"**Time:** {iso_ts}"]
    for k, v in detail_pairs:
        md_lines.append(f"**{k}:** {v}")

    payload: Dict[str, Any] = {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"[Colab2API] {title}"},
                "template": color,
            },
            "elements": [
                {
                    "tag": "markdown",
                    "content": "\n".join(md_lines),
                },
                {
                    "tag": "note",
                    "elements": [
                        {"tag": "plain_text", "content": f"Colab2API Gateway · {event_type} · {iso_ts}"}
                    ],
                },
            ],
        },
    }

    if secret and secret.strip():
        ts_str = str(ts_int)
        payload["timestamp"] = ts_str
        payload["sign"] = compute_feishu_sign(secret.strip(), ts_str)

    raw = _serialize_json_bytes(payload)
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-Colab2API-Event": event_type,
    }
    return payload, raw, headers


def build_slack_payload(
    event_type: str,
    title: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    secret: Optional[str] = None,
    timestamp: Optional[int] = None,
) -> Tuple[Dict[str, Any], bytes, Dict[str, str]]:
    """Build Slack Block Kit webhook JSON."""
    ts_int = int(time.time() if timestamp is None else timestamp)
    iso_ts = _format_iso_ts(ts_int)
    detail_pairs = _details_lines(details)

    blocks: List[Dict[str, Any]] = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": f"[Colab2API] {title}"[:150], "emoji": True},
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Event:*\n`{event_type}`"},
                {"type": "mrkdwn", "text": f"*Severity:*\n`{_event_severity(event_type)}`"},
            ],
        },
    ]

    if detail_pairs:
        fields = [
            {"type": "mrkdwn", "text": f"*{k}:*\n{v}"}
            for k, v in detail_pairs[:10]
        ]
        blocks.append({"type": "section", "fields": fields})

    blocks.append(
        {
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": f"Colab2API Alert · {iso_ts}"}],
        }
    )

    payload: Dict[str, Any] = {
        "text": f"[Colab2API] {title} ({event_type})",
        "blocks": blocks,
    }
    raw = _serialize_json_bytes(payload)
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-Colab2API-Event": event_type,
    }
    if secret and secret.strip():
        headers["X-Colab2API-Signature"] = f"sha256={compute_hmac_sha256_hex(secret.strip(), raw)}"
    return payload, raw, headers


def build_discord_payload(
    event_type: str,
    title: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    secret: Optional[str] = None,
    timestamp: Optional[int] = None,
) -> Tuple[Dict[str, Any], bytes, Dict[str, str]]:
    """Build Discord Embeds webhook JSON."""
    sev = _event_severity(event_type)
    ts_int = int(time.time() if timestamp is None else timestamp)
    iso_ts = _format_iso_ts(ts_int)
    detail_pairs = _details_lines(details)

    fields = [
        {"name": k[:256], "value": (v or "-")[:1024], "inline": len(v) < 48}
        for k, v in detail_pairs[:25]
    ]

    payload: Dict[str, Any] = {
        "username": "Colab2API",
        "embeds": [
            {
                "title": f"[Colab2API] {title}"[:256],
                "description": f"Event: `{event_type}` · Severity: `{sev}`",
                "color": _DISCORD_COLORS.get(sev, 0x2563EB),
                "fields": fields,
                "footer": {"text": "Colab2API GPU Pool Gateway"},
                "timestamp": iso_ts,
            }
        ],
    }
    raw = _serialize_json_bytes(payload)
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-Colab2API-Event": event_type,
    }
    if secret and secret.strip():
        headers["X-Colab2API-Signature"] = f"sha256={compute_hmac_sha256_hex(secret.strip(), raw)}"
    return payload, raw, headers


def build_generic_payload(
    event_type: str,
    title: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    secret: Optional[str] = None,
    timestamp: Optional[int] = None,
) -> Tuple[Dict[str, Any], bytes, Dict[str, str]]:
    """Build generic JSON webhook payload with optional `X-Colab2API-Signature: sha256=...`."""
    ts_int = int(time.time() if timestamp is None else timestamp)
    iso_ts = _format_iso_ts(ts_int)
    payload: Dict[str, Any] = {
        "event": event_type,
        "title": title,
        "severity": _event_severity(event_type),
        "timestamp": iso_ts,
        "source": "colab2api",
        "details": details or {},
    }
    raw = _serialize_json_bytes(payload)
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "X-Colab2API-Event": event_type,
    }
    if secret and secret.strip():
        headers["X-Colab2API-Signature"] = f"sha256={compute_hmac_sha256_hex(secret.strip(), raw)}"
    return payload, raw, headers


def build_webhook_payload(
    provider: str,
    event_type: str,
    title: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    secret: Optional[str] = None,
    timestamp: Optional[int] = None,
) -> Tuple[Dict[str, Any], bytes, Dict[str, str]]:
    """Dispatch payload construction to the provider-specific builder."""
    prov = (provider or "generic").strip().lower()
    if prov == "feishu":
        return build_feishu_payload(event_type, title, details, secret=secret, timestamp=timestamp)
    if prov == "slack":
        return build_slack_payload(event_type, title, details, secret=secret, timestamp=timestamp)
    if prov == "discord":
        return build_discord_payload(event_type, title, details, secret=secret, timestamp=timestamp)
    return build_generic_payload(event_type, title, details, secret=secret, timestamp=timestamp)


# ---------------------------------------------------------------------------
# Async WebhookDispatcher
# ---------------------------------------------------------------------------


class WebhookDispatcher:
    """Async outbound webhook delivery engine with proxy support, loopback bypass & DB telemetry."""

    def __init__(
        self,
        db: Optional[Database] = None,
        *,
        timeout: float = 10.0,
    ) -> None:
        self._db_override = db
        self._timeout = float(timeout)
        self._pending_tasks: Set[asyncio.Task] = set()

    @property
    def db(self) -> Database:
        return self._db_override if self._db_override is not None else get_db()

    @staticmethod
    def webhook_matches_event(webhook: WebhookRecord, event_type: str) -> bool:
        if not webhook.enabled:
            return False
        if event_type == "test":
            return True
        if not webhook.events:
            return True
        ev_set = {e.strip().lower() for e in webhook.events if e and e.strip()}
        return "*" in ev_set or event_type.strip().lower() in ev_set

    async def send_to_webhook(
        self,
        webhook: WebhookRecord,
        event_type: str,
        title: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Deliver one webhook notification and record last_status/last_error/last_triggered_at."""
        _, raw_bytes, headers = build_webhook_payload(
            webhook.provider,
            event_type,
            title,
            details,
            secret=webhook.secret,
        )
        t0 = time.perf_counter()
        now_iso = utc_now_iso()
        status_code: Optional[int] = None
        err_msg: Optional[str] = None
        ok = False

        try:
            async with make_httpx_client(webhook.url, timeout=self._timeout) as client:
                resp = await client.post(webhook.url, content=raw_bytes, headers=headers)
                status_code = int(resp.status_code)
                if 200 <= status_code < 300:
                    ok = True
                    # Feishu returns HTTP 200 with {"code": non-zero, "msg": "..."} on signature errors
                    if (webhook.provider or "").lower() == "feishu":
                        try:
                            jdata = resp.json()
                            if isinstance(jdata, dict) and jdata.get("code") not in (None, 0):
                                ok = False
                                err_msg = f"Feishu error {jdata.get('code')}: {jdata.get('msg') or jdata}"[:400]
                        except Exception:
                            pass
                else:
                    err_msg = f"HTTP {status_code}: {resp.text[:300]}"
        except Exception as exc:
            err_msg = str(exc)[:400]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        try:
            self.db.update_webhook(
                webhook.id,
                {
                    "last_status": status_code,
                    "last_error": err_msg,
                    "last_triggered_at": now_iso,
                },
            )
        except Exception as exc:
            logger.debug("Failed to persist webhook status for %s: %s", webhook.id, exc)

        return {
            "ok": ok,
            "webhook_id": webhook.id,
            "provider": webhook.provider,
            "event": event_type,
            "status_code": status_code,
            "error": err_msg,
            "latency_ms": latency_ms,
            "triggered_at": now_iso,
        }

    async def test_webhook(self, webhook_id: str) -> Dict[str, Any]:
        """Fire a synthetic test notification against a configured webhook."""
        webhook = self.db.get_webhook(webhook_id)
        if not webhook:
            raise KeyError(f"Webhook '{webhook_id}' not found")
        return await self.send_to_webhook(
            webhook,
            "test",
            "Colab2API 测试通知",
            {
                "webhook_id": webhook.id,
                "webhook_name": webhook.name,
                "provider": webhook.provider,
                "message": "Connectivity verification from Colab2API Gateway.",
            },
        )

    async def dispatch_event(
        self,
        event_type: str,
        title: str,
        details: Optional[Dict[str, Any]] = None,
        *,
        background: bool = False,
    ) -> List[Dict[str, Any]]:
        """Deliver an alert event to all enabled matching webhooks.

        When `background=True`, schedules delivery as a non-blocking tracked asyncio task
        and returns immediately; when `background=False`, awaits all deliveries concurrently.
        """
        webhooks = [
            wh
            for wh in self.db.list_webhooks(enabled_only=True)
            if self.webhook_matches_event(wh, event_type)
        ]
        if not webhooks:
            return []

        async def _deliver_all() -> List[Dict[str, Any]]:
            results = await asyncio.gather(
                *(self.send_to_webhook(wh, event_type, title, details) for wh in webhooks),
                return_exceptions=True,
            )
            cleaned: List[Dict[str, Any]] = []
            for idx, r in enumerate(results):
                if isinstance(r, Exception):
                    cleaned.append(
                        {
                            "ok": False,
                            "webhook_id": webhooks[idx].id,
                            "provider": webhooks[idx].provider,
                            "event": event_type,
                            "status_code": None,
                            "error": str(r),
                            "latency_ms": 0.0,
                            "triggered_at": utc_now_iso(),
                        }
                    )
                else:
                    cleaned.append(r)
            return cleaned

        if background:
            task = asyncio.create_task(_deliver_all(), name=f"webhook-{event_type}")
            self._track_task(task)
            return []

        return await _deliver_all()

    def fire_event(
        self,
        event_type: str,
        title: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> Optional[asyncio.Task]:
        """Fire-and-forget non-blocking webhook dispatch safe to call from sync or async code."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        try:
            matched = [
                wh
                for wh in self.db.list_webhooks(enabled_only=True)
                if self.webhook_matches_event(wh, event_type)
            ]
        except Exception:
            return None
        if not matched:
            return None
        task = loop.create_task(
            self.dispatch_event(event_type, title, details, background=False),
            name=f"webhook-{event_type}",
        )
        self._track_task(task)
        return task

    def _track_task(self, task: asyncio.Task) -> None:
        self._pending_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._pending_tasks.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    logger.debug("Background webhook dispatch error: %s", exc)

        task.add_done_callback(_done)

    async def wait_pending(self, timeout: float = 5.0) -> None:
        """Drain any in-flight background webhook tasks (useful on shutdown and in tests)."""
        if not self._pending_tasks:
            return
        pending = list(self._pending_tasks)
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=timeout)
        except asyncio.TimeoutError:
            for t in pending:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


# ---------------------------------------------------------------------------
# Module Singleton
# ---------------------------------------------------------------------------


_dispatcher_instance: Optional[WebhookDispatcher] = None


def get_webhook_dispatcher() -> WebhookDispatcher:
    global _dispatcher_instance
    if _dispatcher_instance is None:
        _dispatcher_instance = WebhookDispatcher()
    return _dispatcher_instance


def set_webhook_dispatcher(instance: WebhookDispatcher) -> WebhookDispatcher:
    global _dispatcher_instance
    _dispatcher_instance = instance
    return instance

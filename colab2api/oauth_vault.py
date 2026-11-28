"""Per-account OAuth2 & ADC credential vault for Colab2API.

Stores each account's OAuth2 authorized-user token in an isolated JSON file under
``data/credentials/<account_id>.json`` using atomic writes and POSIX 0600
permissions. Never writes to or mutates the global OS keyring.

Designed for headless Linux servers first (Web UI remote OAuth copy-paste flow,
Token JSON upload/export, ADC file loading without mutating ``os.environ``),
while gracefully supporting optional OS keyring read-only import on desktop hosts.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qs, urlparse

import google.auth
import requests
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from colab2api import CREDENTIALS_DIR
from colab2api.schemas import AccountRecord

logger = logging.getLogger(__name__)

# Mirror constants from colab_cli.auth (with safe fallbacks if colab_cli is absent)
try:
    from colab_cli.auth import (
        KEYRING_SERVICE_NAME,
        KEYRING_USERNAME,
        PUBLIC_SCOPES,
        REMOTE_REDIRECT_URI,
    )
except Exception:
    PUBLIC_SCOPES = [
        "openid",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/colaboratory",
        "https://www.googleapis.com/auth/drive.file",
    ]
    REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
    KEYRING_SERVICE_NAME = "google-colab-cli"
    KEYRING_USERNAME = "oauth_token"

TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
DEFAULT_FLOW_TTL_SEC = 900  # 15 minutes
DEFAULT_EXPIRING_SOON_MINUTES = 15
_SAFE_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REAUTH_ERROR_MARKERS = (
    "reauth_required",
    "invalid_grant",
    "token has been expired or revoked",
    "revoked",
    "unauthorized_client",
)


class ReauthRequiredError(RuntimeError):
    """Raised when an account's credentials cannot be refreshed and need re-authorization."""


class KeyringUnavailableError(RuntimeError):
    """Raised when the OS keyring backend is unavailable (e.g., headless Linux servers)."""


# ---------------------------------------------------------------------------
# Loopback-safe Proxy Helpers & Sessions
# ---------------------------------------------------------------------------


def is_loopback_url(url: str) -> bool:
    """Return True if ``url`` points to a loopback address (localhost, 127.0.0.1, ::1)."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        return host in ("localhost", "127.0.0.1", "::1") or host.startswith("127.")
    except Exception:
        return False


def _normalize_proxy_url(proxy_url: Optional[str]) -> Optional[str]:
    if not proxy_url:
        return None
    cleaned = str(proxy_url).strip()
    return cleaned if cleaned else None


class LoopbackBypassSession(requests.Session):
    """``requests.Session`` honoring an explicit proxy while ALWAYS bypassing loopback hosts."""

    def __init__(self, *, proxy_url: Optional[str] = None) -> None:
        super().__init__()
        self._configured_proxy_url = _normalize_proxy_url(proxy_url)
        if self._configured_proxy_url:
            self.proxies.update(
                {
                    "http": self._configured_proxy_url,
                    "https": self._configured_proxy_url,
                    "no_proxy": "localhost,127.0.0.1,::1",
                }
            )

    def merge_environment_settings(self, url, proxies, stream, verify, cert):  # type: ignore[override]
        merged = super().merge_environment_settings(url, proxies, stream, verify, cert)
        if is_loopback_url(url):
            merged["proxies"] = {}
        return merged


class LoopbackBypassAuthorizedSession(AuthorizedSession):
    """``AuthorizedSession`` honoring an explicit proxy while ALWAYS bypassing loopback hosts."""

    def __init__(self, credentials: Any, *, proxy_url: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(credentials, **kwargs)
        self._configured_proxy_url = _normalize_proxy_url(proxy_url)
        if self._configured_proxy_url:
            self.proxies.update(
                {
                    "http": self._configured_proxy_url,
                    "https": self._configured_proxy_url,
                    "no_proxy": "localhost,127.0.0.1,::1",
                }
            )

    def merge_environment_settings(self, url, proxies, stream, verify, cert):  # type: ignore[override]
        merged = super().merge_environment_settings(url, proxies, stream, verify, cert)
        if is_loopback_url(url):
            merged["proxies"] = {}
        return merged


# ---------------------------------------------------------------------------
# Timestamp, Auth Code & Status Helpers
# ---------------------------------------------------------------------------


def _dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _is_expiring_within(expiry: Optional[datetime], seconds: int = 120) -> bool:
    if expiry is None:
        return False
    dt = expiry.replace(tzinfo=timezone.utc) if expiry.tzinfo is None else expiry.astimezone(timezone.utc)
    return (dt - datetime.now(timezone.utc)).total_seconds() <= seconds


def _extract_auth_code(raw_code: str) -> str:
    """Extract OAuth authorization code even if the user pasted a full redirect URL."""
    s = (raw_code or "").strip()
    if s.startswith(("http://", "https://")):
        try:
            qs = parse_qs(urlparse(s).query)
            if qs.get("code"):
                return qs["code"][0].strip()
        except Exception:
            pass
    return s


def _looks_like_reauth_error(last_error: Optional[str]) -> bool:
    if not last_error:
        return False
    low = str(last_error).lower()
    return any(marker in low for marker in _REAUTH_ERROR_MARKERS)


def _acc_field(account_rec: Union[AccountRecord, Dict[str, Any]], key: str, default: Any = None) -> Any:
    if isinstance(account_rec, dict):
        return account_rec.get(key, default)
    return getattr(account_rec, key, default)


def compute_token_status(
    *,
    auth_provider: str = "oauth2",
    token_vault_path: Optional[str] = None,
    token_expires_at: Optional[str] = None,
    adc_credentials_path: Optional[str] = None,
    last_error: Optional[str] = None,
    expiring_soon_minutes: int = DEFAULT_EXPIRING_SOON_MINUTES,
    now: Optional[datetime] = None,
) -> str:
    """Compute live token status: ``valid`` | ``expiring_soon`` | ``expired`` | ``reauth_required`` | ``unlinked``."""
    provider = (auth_provider or "oauth2").strip().lower()
    current = now or datetime.now(timezone.utc)

    if provider == "adc":
        if not adc_credentials_path or not Path(adc_credentials_path).is_file():
            return "reauth_required" if _looks_like_reauth_error(last_error) else "unlinked"
        if _looks_like_reauth_error(last_error):
            return "reauth_required"
        exp_dt = _parse_iso_dt(token_expires_at)
        if exp_dt is not None:
            delta = (exp_dt - current).total_seconds()
            if delta <= 0:
                return "expired"
            if delta <= expiring_soon_minutes * 60:
                return "expiring_soon"
        return "valid"

    # OAuth2 provider
    if not token_vault_path:
        return "unlinked"
    vault_file = Path(token_vault_path)
    if not vault_file.is_file():
        return "unlinked"
    if _looks_like_reauth_error(last_error):
        return "reauth_required"

    vault_data: Optional[Dict[str, Any]] = None
    try:
        raw_obj = json.loads(vault_file.read_text(encoding="utf-8"))
        if isinstance(raw_obj, dict):
            vault_data = raw_obj
    except Exception:
        return "reauth_required"

    if not vault_data:
        return "reauth_required"

    has_refresh = bool(vault_data.get("refresh_token"))
    has_access = bool(vault_data.get("token") or vault_data.get("access_token"))
    if not has_refresh and not has_access:
        return "reauth_required"

    exp_dt = _parse_iso_dt(token_expires_at) or _parse_iso_dt(vault_data.get("expiry"))
    if exp_dt is not None:
        delta = (exp_dt - current).total_seconds()
        if delta <= 0:
            return "expired" if has_refresh else "reauth_required"
        if delta <= expiring_soon_minutes * 60:
            return "expiring_soon"
        return "valid"

    return "valid"


def _atomic_write_private_json(target_path: Path, payload_text: str) -> None:
    """Atomically write JSON text to ``target_path`` with owner-only permissions (0600 on POSIX)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload_text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if os.name != "nt":
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        os.replace(str(tmp_path), str(target_path))
        if os.name != "nt":
            try:
                os.chmod(target_path, 0o600)
            except OSError:
                pass
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


@dataclass
class _PendingFlow:
    flow: InstalledAppFlow
    state: str
    mode: str
    redirect_uri: str
    created_at: float
    account_id: Optional[str] = None


# ---------------------------------------------------------------------------
# OAuthVault
# ---------------------------------------------------------------------------


class OAuthVault:
    """Per-account credential vault with PKCE Web OAuth, atomic refresh, and ADC isolation."""

    def __init__(
        self,
        credentials_dir: Optional[Union[str, Path]] = None,
        *,
        flow_ttl_sec: int = DEFAULT_FLOW_TTL_SEC,
    ) -> None:
        self.credentials_dir = Path(credentials_dir) if credentials_dir else CREDENTIALS_DIR
        self.credentials_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(self.credentials_dir, 0o700)
            except OSError:
                pass
        self.flow_ttl_sec = int(flow_ttl_sec)
        self._flow_lock = threading.Lock()
        self._pending_flows: Dict[str, _PendingFlow] = {}
        self._locks_guard = threading.Lock()
        self._account_locks: Dict[str, threading.Lock] = {}

    def _get_account_lock(self, account_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._account_locks.get(account_id)
            if lock is None:
                lock = threading.Lock()
                self._account_locks[account_id] = lock
            return lock

    def vault_path_for(self, account_id: str) -> Path:
        aid = str(account_id or "").strip()
        if not aid or not _SAFE_ACCOUNT_ID_RE.match(aid):
            raise ValueError(f"Invalid account_id for vault storage: {account_id!r}")
        return self.credentials_dir / f"{aid}.json"

    def _resolve_vault_path(
        self, account_id: str, account_rec: Optional[Union[AccountRecord, Dict[str, Any]]] = None
    ) -> Path:
        explicit = _acc_field(account_rec, "token_vault_path") if account_rec is not None else None
        if explicit:
            return Path(str(explicit))
        return self.vault_path_for(account_id)

    # ------------------------------------------------------------------
    # Client OAuth Config & 2-Step PKCE Web Flow
    # ------------------------------------------------------------------

    @staticmethod
    def load_client_oauth_config(client_oauth_config_path: Optional[str] = None) -> Dict[str, Any]:
        """Load OAuth client config from explicit path, bundled colab_cli resource, or home fallback."""
        if client_oauth_config_path:
            p = Path(client_oauth_config_path).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Client OAuth config file not found: {p}")
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Client OAuth config JSON must be an object")
            return data

        try:
            res = resources.files("colab_cli").joinpath("oauth_config.json")
            if res.is_file():
                data = json.loads(res.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception as exc:
            logger.debug("Could not load bundled colab_cli/oauth_config.json: %s", exc)

        fallback = Path.home() / ".colab-cli-oauth-config.json"
        if fallback.is_file():
            data = json.loads(fallback.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data

        raise FileNotFoundError(
            "No Google OAuth client config found (colab_cli/oauth_config.json missing). "
            "Provide client_oauth_config_path."
        )

    def _purge_expired_flows_locked(self, now_mono: Optional[float] = None) -> None:
        now = now_mono if now_mono is not None else time.monotonic()
        expired_keys = [
            st for st, entry in self._pending_flows.items() if (now - entry.created_at) > self.flow_ttl_sec
        ]
        for st in expired_keys:
            self._pending_flows.pop(st, None)

    def start_oauth_flow(
        self,
        *,
        mode: str = "remote",
        redirect_uri: Optional[str] = None,
        client_oauth_config_path: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start a 2-step PKCE OAuth2 flow and cache the exact ``InstalledAppFlow`` by ``state``."""
        norm_mode = (mode or "remote").strip().lower()
        if norm_mode not in ("remote", "loopback"):
            raise ValueError(f"Unsupported OAuth mode: {mode!r} (expected 'remote' or 'loopback')")

        client_config = self.load_client_oauth_config(client_oauth_config_path)
        flow = InstalledAppFlow.from_client_config(client_config, scopes=list(PUBLIC_SCOPES))

        if norm_mode == "remote":
            target_redirect = (redirect_uri or REMOTE_REDIRECT_URI).strip()
            flow.redirect_uri = target_redirect
            auth_url, state = flow.authorization_url(
                prompt="consent",
                access_type="offline",
                token_usage="remote",
            )
        else:
            target_redirect = (
                redirect_uri or "http://localhost:7860/admin/api/accounts/oauth/callback"
            ).strip()
            flow.redirect_uri = target_redirect
            auth_url, state = flow.authorization_url(
                prompt="consent",
                access_type="offline",
            )

        with self._flow_lock:
            self._purge_expired_flows_locked()
            self._pending_flows[state] = _PendingFlow(
                flow=flow,
                state=state,
                mode=norm_mode,
                redirect_uri=target_redirect,
                created_at=time.monotonic(),
                account_id=account_id,
            )

        return {
            "state": state,
            "auth_url": auth_url,
            "redirect_uri": target_redirect,
            "mode": norm_mode,
            "expires_in_sec": self.flow_ttl_sec,
        }

    def complete_oauth_flow(
        self,
        state: str,
        code: str,
        *,
        proxy_url: Optional[str] = None,
        account_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exchange authorization code using cached ``InstalledAppFlow`` (preserving PKCE code_verifier)."""
        clean_state = (state or "").strip()
        clean_code = _extract_auth_code(code)
        if not clean_state:
            raise ValueError("Missing OAuth state")
        if not clean_code:
            raise ValueError("Missing OAuth authorization code")

        with self._flow_lock:
            self._purge_expired_flows_locked()
            pending = self._pending_flows.get(clean_state)

        if pending is None:
            raise ValueError("Invalid or expired OAuth state. Please start authorization again.")

        flow = pending.flow
        eff_proxy = _normalize_proxy_url(proxy_url)
        if eff_proxy and hasattr(flow, "oauth2session"):
            flow.oauth2session.proxies.update(
                {
                    "http": eff_proxy,
                    "https": eff_proxy,
                    "no_proxy": "localhost,127.0.0.1,::1",
                }
            )

        flow.fetch_token(code=clean_code)

        # Pop state after successful exchange so it cannot be replayed
        with self._flow_lock:
            self._pending_flows.pop(clean_state, None)

        creds = flow.credentials
        creds_json_str = creds.to_json()
        creds_dict = json.loads(creds_json_str)

        token_info = self.fetch_token_info(creds.token, proxy_url=eff_proxy)
        email = str(token_info.get("email") or "").strip()
        scopes = token_info.get("scopes") or list(creds.scopes or PUBLIC_SCOPES)
        expires_at = token_info.get("expires_at") or _dt_to_iso(creds.expiry)

        target_aid = account_id or pending.account_id
        saved_path: Optional[str] = None
        if target_aid:
            saved_path = str(self.save_credentials(target_aid, creds_dict))

        return {
            "credentials": creds_dict,
            "credentials_json": creds_json_str,
            "email": email,
            "scopes": scopes,
            "token_expires_at": expires_at,
            "account_id": target_aid,
            "token_vault_path": saved_path,
        }

    # ------------------------------------------------------------------
    # Token Info Telemetry
    # ------------------------------------------------------------------

    @staticmethod
    def fetch_token_info(
        access_token: Optional[str],
        *,
        proxy_url: Optional[str] = None,
        timeout: float = 10.0,
    ) -> Dict[str, Any]:
        """Query Google's tokeninfo endpoint for email, scopes, and expiry (best-effort)."""
        if not access_token:
            return {"email": "", "scopes": [], "expires_at": None}
        try:
            with LoopbackBypassSession(proxy_url=proxy_url) as sess:
                resp = sess.get(
                    TOKENINFO_URL,
                    params={"access_token": access_token},
                    timeout=timeout,
                )
            if resp.status_code != 200:
                return {"email": "", "scopes": [], "expires_at": None}
            data = resp.json()
            if not isinstance(data, dict):
                return {"email": "", "scopes": [], "expires_at": None}
            email = str(data.get("email") or "").strip()
            raw_scope = str(data.get("scope") or "").strip()
            scopes = [s for s in raw_scope.split() if s] if raw_scope else []
            expires_at: Optional[str] = None
            if data.get("exp"):
                try:
                    exp_ts = int(data["exp"])
                    expires_at = datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                except Exception:
                    expires_at = None
            elif data.get("expires_in"):
                try:
                    exp_ts = int(time.time()) + int(data["expires_in"])
                    expires_at = datetime.fromtimestamp(exp_ts, tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                except Exception:
                    expires_at = None
            return {"email": email, "scopes": scopes, "expires_at": expires_at, "raw": data}
        except Exception as exc:
            logger.debug("tokeninfo lookup failed (non-fatal): %s", exc)
            return {"email": "", "scopes": [], "expires_at": None}

    # ------------------------------------------------------------------
    # Keyring Import (Read-Only, Headless Linux Safe) & JSON Import/Export
    # ------------------------------------------------------------------

    @staticmethod
    def is_keyring_available() -> Tuple[bool, Optional[str]]:
        """Check whether an OS keyring backend is usable without crashing on headless Linux."""
        try:
            import keyring  # type: ignore

            kr = keyring.get_keyring()
            cls_name = f"{kr.__class__.__module__}.{kr.__class__.__name__}".lower()
            if "fail" in cls_name or "null" in cls_name:
                return (
                    False,
                    "OS keyring backend is unavailable on headless Linux; use Web OAuth or upload credentials JSON.",
                )
            return True, None
        except Exception as exc:
            return (
                False,
                f"OS keyring is unavailable on this host ({exc}); use Web OAuth or upload credentials JSON.",
            )

    def import_from_keyring(
        self,
        account_id: Optional[str] = None,
        *,
        proxy_url: Optional[str] = None,
        probe_tokeninfo: bool = True,
    ) -> Dict[str, Any]:
        """Read-only import of the legacy ``google-colab-cli`` OS keyring token into the JSON vault.

        Never mutates or deletes the OS keyring entry. Fails gracefully with
        ``KeyringUnavailableError`` on headless Linux servers without a keyring backend.
        """
        available, reason = self.is_keyring_available()
        if not available:
            raise KeyringUnavailableError(reason or "OS keyring unavailable on headless Linux")

        try:
            import keyring  # type: ignore

            raw_token = keyring.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
        except Exception as exc:
            raise KeyringUnavailableError(
                f"OS keyring unavailable or locked ({exc}); use Web OAuth or upload credentials JSON."
            ) from exc

        if not raw_token or not str(raw_token).strip():
            raise ValueError(
                f"No OAuth token found in OS keyring ({KEYRING_SERVICE_NAME}/{KEYRING_USERNAME})."
            )

        return self.import_from_json(
            raw_token,
            account_id=account_id,
            proxy_url=proxy_url,
            probe_tokeninfo=probe_tokeninfo,
        )

    def import_from_json(
        self,
        raw_json: Union[str, Dict[str, Any]],
        account_id: Optional[str] = None,
        *,
        proxy_url: Optional[str] = None,
        probe_tokeninfo: bool = True,
    ) -> Dict[str, Any]:
        """Validate and optionally persist an authorized-user OAuth2 (or ADC) JSON payload."""
        if isinstance(raw_json, str):
            try:
                data = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid credentials JSON: {exc}") from exc
        elif isinstance(raw_json, dict):
            data = dict(raw_json)
        else:
            raise ValueError("credentials_json must be a JSON string or dict")

        if not isinstance(data, dict):
            raise ValueError("Credentials JSON must decode to a JSON object")

        cred_type = str(data.get("type") or "").strip().lower()
        if cred_type == "service_account":
            if not data.get("client_email") or not data.get("private_key"):
                raise ValueError("Service account JSON requires 'client_email' and 'private_key'")
            normalized_str = json.dumps(data, indent=2, ensure_ascii=False)
            saved_path: Optional[str] = None
            if account_id:
                saved_path = str(self.save_credentials(account_id, data))
            return {
                "credentials": data,
                "credentials_json": normalized_str,
                "email": str(data.get("client_email") or ""),
                "scopes": list(PUBLIC_SCOPES),
                "token_expires_at": None,
                "auth_provider": "adc",
                "account_id": account_id,
                "token_vault_path": saved_path,
            }

        # Authorized-user OAuth2 JSON
        if not data.get("client_id") or (
            not data.get("refresh_token") and not data.get("token") and not data.get("access_token")
        ):
            raise ValueError(
                "Authorized-user credentials JSON must contain 'client_id' and 'refresh_token' (or 'token')."
            )

        if "token" not in data and data.get("access_token"):
            data["token"] = data["access_token"]

        scopes = data.get("scopes") if isinstance(data.get("scopes"), list) and data.get("scopes") else list(PUBLIC_SCOPES)
        creds = Credentials.from_authorized_user_info(data, scopes=scopes)
        normalized_str = creds.to_json()
        normalized_dict = json.loads(normalized_str)

        email = str(data.get("email") or "").strip()
        expires_at = _dt_to_iso(creds.expiry) or (str(data["expiry"]) if data.get("expiry") else None)

        if probe_tokeninfo and creds.token and (not email or not expires_at):
            info = self.fetch_token_info(creds.token, proxy_url=proxy_url)
            if not email and info.get("email"):
                email = str(info["email"])
            if info.get("scopes"):
                scopes = info["scopes"]
            if not expires_at and info.get("expires_at"):
                expires_at = info["expires_at"]

        saved_path = None
        if account_id:
            saved_path = str(self.save_credentials(account_id, normalized_dict))

        return {
            "credentials": normalized_dict,
            "credentials_json": normalized_str,
            "email": email,
            "scopes": scopes,
            "token_expires_at": expires_at,
            "auth_provider": "oauth2",
            "account_id": account_id,
            "token_vault_path": saved_path,
        }

    def save_credentials(
        self,
        account_id: str,
        creds_or_data: Union[Credentials, Dict[str, Any], str],
    ) -> Path:
        """Atomically persist credentials JSON for ``account_id`` under ``credentials_dir``."""
        target = self.vault_path_for(account_id)
        if isinstance(creds_or_data, Credentials):
            payload = creds_or_data.to_json()
        elif isinstance(creds_or_data, dict):
            payload = json.dumps(creds_or_data, indent=2, ensure_ascii=False)
        elif isinstance(creds_or_data, str):
            json.loads(creds_or_data)  # validate JSON before touching disk
            payload = creds_or_data
        else:
            raise TypeError(f"Unsupported credentials payload type: {type(creds_or_data)!r}")

        lock = self._get_account_lock(account_id)
        with lock:
            _atomic_write_private_json(target, payload)
        return target

    def export_account_json(
        self,
        account_id: str,
        account_rec: Optional[Union[AccountRecord, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Read and return the isolated credential JSON dict for ``account_id``."""
        target = self._resolve_vault_path(account_id, account_rec)
        if not target.is_file():
            raise FileNotFoundError(f"No credential vault file found for account '{account_id}'")
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Corrupted credential vault file for account '{account_id}'")
        return data

    def delete_credentials(self, account_id: str) -> bool:
        """Delete an account's isolated JSON vault file (never touches OS keyring)."""
        target = self.vault_path_for(account_id)
        lock = self._get_account_lock(account_id)
        with lock:
            if target.exists():
                target.unlink(missing_ok=True)
                return True
            return False

    # ------------------------------------------------------------------
    # Credential Loading, Per-Account Locked Refresh & AuthorizedSession
    # ------------------------------------------------------------------

    def get_credentials(
        self,
        account_rec: Union[AccountRecord, Dict[str, Any]],
        *,
        global_proxy_url: Optional[str] = None,
        auto_refresh: bool = True,
        db: Any = None,
    ) -> Any:
        """Load per-account Google credentials with thread-safe refresh & atomic persistence.

        - OAuth2 accounts load exclusively from ``data/credentials/<account_id>.json``.
        - ADC accounts load via ``google.auth.load_credentials_from_file()`` without mutating
          global ``os.environ``.
        - Never touches the global OS keyring.
        """
        account_id = str(_acc_field(account_rec, "id", "") or "").strip()
        if not account_id:
            raise ValueError("Account record is missing 'id'")
        provider = str(_acc_field(account_rec, "auth_provider", "oauth2") or "oauth2").strip().lower()
        effective_proxy = _normalize_proxy_url(_acc_field(account_rec, "proxy_url")) or _normalize_proxy_url(
            global_proxy_url
        )

        lock = self._get_account_lock(account_id)
        with lock:
            if provider == "adc":
                return self._load_adc_credentials_locked(
                    account_id=account_id,
                    adc_path=_acc_field(account_rec, "adc_credentials_path"),
                    proxy_url=effective_proxy,
                    auto_refresh=auto_refresh,
                    db=db,
                )

            vault_path = self._resolve_vault_path(account_id, account_rec)
            if not vault_path.is_file():
                raise FileNotFoundError(
                    f"Account '{account_id}' has no isolated credential file at {vault_path}. "
                    "Authorize via Web OAuth or import credentials JSON."
                )

            info = json.loads(vault_path.read_text(encoding="utf-8"))
            if not isinstance(info, dict):
                raise ReauthRequiredError(f"Corrupted credential JSON for account '{account_id}'")

            scopes = (
                info.get("scopes")
                if isinstance(info.get("scopes"), list) and info.get("scopes")
                else list(PUBLIC_SCOPES)
            )
            creds = Credentials.from_authorized_user_info(info, scopes=scopes)

            needs_refresh = auto_refresh and (
                not creds.valid or _is_expiring_within(creds.expiry, seconds=120)
            )
            if needs_refresh:
                if not creds.refresh_token:
                    msg = f"reauth_required: Token expired and no refresh_token for account '{account_id}'"
                    self._best_effort_update_db_error(db, account_id, msg)
                    raise ReauthRequiredError(msg)
                try:
                    with LoopbackBypassSession(proxy_url=effective_proxy) as refresh_sess:
                        creds.refresh(Request(session=refresh_sess))
                except (RefreshError, Exception) as exc:
                    msg = f"reauth_required: Token refresh failed for account '{account_id}': {exc}"
                    self._best_effort_update_db_error(db, account_id, msg)
                    raise ReauthRequiredError(msg) from exc

                # Atomically persist refreshed token back to per-account JSON vault
                _atomic_write_private_json(vault_path, creds.to_json())

                if db is not None and hasattr(db, "update_account"):
                    try:
                        db.update_account(
                            account_id,
                            token_vault_path=str(vault_path),
                            token_expires_at=_dt_to_iso(creds.expiry),
                            token_scopes=list(creds.scopes or scopes),
                            last_error=None,
                        )
                    except Exception as exc:
                        logger.debug("Non-fatal DB metadata update after token refresh: %s", exc)

            return creds

    def _load_adc_credentials_locked(
        self,
        *,
        account_id: str,
        adc_path: Optional[str],
        proxy_url: Optional[str],
        auto_refresh: bool,
        db: Any,
    ) -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Your application has authenticated using end user credentials.*",
                category=UserWarning,
            )
            if adc_path:
                path_obj = Path(adc_path).expanduser()
                if not path_obj.is_file():
                    raise FileNotFoundError(
                        f"ADC credentials file not found for account '{account_id}': {path_obj}"
                    )
                creds, _ = google.auth.load_credentials_from_file(
                    str(path_obj),
                    scopes=list(PUBLIC_SCOPES),
                )
            else:
                creds, _ = google.auth.default(scopes=list(PUBLIC_SCOPES))

        if getattr(creds, "requires_scopes", False):
            try:
                creds = creds.with_scopes(list(PUBLIC_SCOPES))
            except Exception:
                pass

        if auto_refresh and (not creds.valid or _is_expiring_within(getattr(creds, "expiry", None), seconds=120)):
            try:
                with LoopbackBypassSession(proxy_url=proxy_url) as refresh_sess:
                    creds.refresh(Request(session=refresh_sess))
            except (RefreshError, Exception) as exc:
                msg = f"reauth_required: ADC refresh failed for account '{account_id}': {exc}"
                self._best_effort_update_db_error(db, account_id, msg)
                raise ReauthRequiredError(msg) from exc

            if db is not None and hasattr(db, "update_account"):
                try:
                    db.update_account(
                        account_id,
                        token_expires_at=_dt_to_iso(getattr(creds, "expiry", None)),
                        last_error=None,
                    )
                except Exception:
                    pass

        return creds

    @staticmethod
    def _best_effort_update_db_error(db: Any, account_id: str, error_msg: str) -> None:
        if db is not None and hasattr(db, "update_account"):
            try:
                db.update_account(account_id, last_error=error_msg, status="error")
            except Exception:
                pass

    def build_authorized_session(
        self,
        account_rec: Union[AccountRecord, Dict[str, Any]],
        *,
        global_proxy_url: Optional[str] = None,
        auto_refresh: bool = True,
        db: Any = None,
    ) -> AuthorizedSession:
        """Build a per-account ``AuthorizedSession`` honoring proxy_url while bypassing loopback."""
        creds = self.get_credentials(
            account_rec,
            global_proxy_url=global_proxy_url,
            auto_refresh=auto_refresh,
            db=db,
        )
        effective_proxy = _normalize_proxy_url(_acc_field(account_rec, "proxy_url")) or _normalize_proxy_url(
            global_proxy_url
        )
        return LoopbackBypassAuthorizedSession(creds, proxy_url=effective_proxy)

    # ------------------------------------------------------------------
    # Token Status & Telemetry
    # ------------------------------------------------------------------

    def get_token_status(
        self,
        account_rec: Union[AccountRecord, Dict[str, Any]],
        *,
        expiring_soon_minutes: int = DEFAULT_EXPIRING_SOON_MINUTES,
        now: Optional[datetime] = None,
    ) -> str:
        """Return ``valid`` | ``expiring_soon`` | ``expired`` | ``reauth_required`` | ``unlinked``."""
        account_id = str(_acc_field(account_rec, "id", "") or "").strip()
        provider = str(_acc_field(account_rec, "auth_provider", "oauth2") or "oauth2").strip().lower()
        vault_path = _acc_field(account_rec, "token_vault_path")
        if not vault_path and provider == "oauth2" and account_id:
            try:
                cand = self.vault_path_for(account_id)
                if cand.is_file():
                    vault_path = str(cand)
            except ValueError:
                vault_path = None

        return compute_token_status(
            auth_provider=provider,
            token_vault_path=vault_path,
            token_expires_at=_acc_field(account_rec, "token_expires_at"),
            adc_credentials_path=_acc_field(account_rec, "adc_credentials_path"),
            last_error=_acc_field(account_rec, "last_error"),
            expiring_soon_minutes=expiring_soon_minutes,
            now=now,
        )

    def get_token_telemetry(
        self,
        account_rec: Union[AccountRecord, Dict[str, Any]],
        *,
        expiring_soon_minutes: int = DEFAULT_EXPIRING_SOON_MINUTES,
    ) -> Dict[str, Any]:
        """Return structured token health telemetry for UI badges and admin diagnostics."""
        account_id = str(_acc_field(account_rec, "id", "") or "").strip()
        provider = str(_acc_field(account_rec, "auth_provider", "oauth2") or "oauth2").strip().lower()
        vault_path = _acc_field(account_rec, "token_vault_path")
        if not vault_path and provider == "oauth2" and account_id:
            try:
                cand = self.vault_path_for(account_id)
                if cand.is_file():
                    vault_path = str(cand)
            except ValueError:
                vault_path = None

        status = self.get_token_status(account_rec, expiring_soon_minutes=expiring_soon_minutes)
        expires_at = _acc_field(account_rec, "token_expires_at")
        scopes = list(_acc_field(account_rec, "token_scopes") or [])
        has_refresh = False

        if vault_path and Path(vault_path).is_file():
            try:
                raw = json.loads(Path(vault_path).read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    has_refresh = bool(raw.get("refresh_token"))
                    if not expires_at and raw.get("expiry"):
                        expires_at = _dt_to_iso(_parse_iso_dt(raw.get("expiry")))
                    if not scopes and isinstance(raw.get("scopes"), list):
                        scopes = [str(s) for s in raw["scopes"]]
            except Exception:
                pass

        expires_in_sec: Optional[int] = None
        exp_dt = _parse_iso_dt(expires_at)
        if exp_dt is not None:
            expires_in_sec = int((exp_dt - datetime.now(timezone.utc)).total_seconds())

        return {
            "token_status": status,
            "token_expires_at": expires_at,
            "expires_in_sec": expires_in_sec,
            "token_scopes": scopes,
            "has_refresh_token": has_refresh,
            "token_vault_path": vault_path,
        }


# ---------------------------------------------------------------------------
# Process-Wide Singleton Accessors
# ---------------------------------------------------------------------------

_vault_instance: Optional[OAuthVault] = None


def get_oauth_vault() -> OAuthVault:
    global _vault_instance
    if _vault_instance is None:
        _vault_instance = OAuthVault()
    return _vault_instance


def set_oauth_vault(instance: OAuthVault) -> OAuthVault:
    """Replace the global OAuthVault instance (for isolated tests)."""
    global _vault_instance
    _vault_instance = instance
    return instance

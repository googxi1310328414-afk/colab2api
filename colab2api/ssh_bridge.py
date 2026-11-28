"""Windows O_BINARY-safe WebSocket-to-stdio ProxyCommand helper for Colab SSH.

Usage (configured automatically in OpenSSH ProxyCommand):
    python -m colab2api.ssh_bridge <proxy_url> <proxy_token> <pubkey_path> [--mode proxy] [--proxy http://...]

Google Colab exposes SSH over WebSocket at:
    wss://<proxy_netloc>/colab/ssh?colab-runtime-proxy-token=<jwt>&colab-client-agent=colab-cli&colab-client-agent=ssh-mode-<mode>
with header:
    X-Colab-Ssh-Pubkey: <ssh-ed25519 ...>

Upstream `colab_cli/commands/ssh.py` omits `msvcrt.setmode(..., os.O_BINARY)` on
Windows (`win32`), which can corrupt binary SSH frames via CRLF/0x1A translation.
This module forces binary stdio on Windows before bridging raw frames.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Sequence, Tuple
from urllib.parse import quote, urlparse

import websocket


SSH_WS_PATH = "/colab/ssh"
PUBKEY_HEADER = "X-Colab-Ssh-Pubkey"
CLIENT_AGENT_HEADER = "X-Colab-Client-Agent"
CLIENT_AGENT_VALUE = "colab-cli"
VALID_SSH_MODES = ("proxy", "interactive", "cmd")
DATA_OPCODES = (websocket.ABNF.OPCODE_BINARY, websocket.ABNF.OPCODE_TEXT)


def configure_binary_stdio(
    stdin_stream: Optional[BinaryIO] = None,
    stdout_stream: Optional[BinaryIO] = None,
) -> bool:
    """Switch stdin/stdout file descriptors to O_BINARY on Windows to prevent CRLF/EOF corruption.

    Returns True if binary mode was applied (win32), False otherwise.
    """
    if sys.platform != "win32":
        return False

    import msvcrt  # Windows-only stdlib module

    in_stream = stdin_stream if stdin_stream is not None else getattr(sys.stdin, "buffer", sys.stdin)
    out_stream = stdout_stream if stdout_stream is not None else getattr(sys.stdout, "buffer", sys.stdout)

    applied = False
    for stream in (in_stream, out_stream):
        if stream is None or not hasattr(stream, "fileno"):
            continue
        try:
            fd = stream.fileno()
        except (OSError, ValueError, AttributeError):
            continue
        msvcrt.setmode(fd, os.O_BINARY)
        applied = True
    return applied


def load_pubkey(pubkey_path_or_text: str) -> str:
    """Load an SSH public key from a file path (or raw key text) and reject RSA keys."""
    raw = (pubkey_path_or_text or "").strip()
    if not raw:
        raise ValueError("SSH public key path is required")

    if raw.startswith(("ssh-ed25519 ", "ecdsa-sha2-")):
        pubkey = raw
    elif raw.startswith("ssh-rsa "):
        raise ValueError(
            "Unsupported SSH key type 'ssh-rsa': Google Colab rejects RSA keys (HTTP 400). "
            "Use an Ed25519 key (ssh-ed25519)."
        )
    else:
        path = Path(os.path.expanduser(raw))
        if not path.exists():
            raise FileNotFoundError(f"SSH public key file not found: {path}")
        pubkey = path.read_text(encoding="utf-8").strip()

    if not pubkey:
        raise ValueError(f"SSH public key is empty: {pubkey_path_or_text}")
    if pubkey.startswith("ssh-rsa ") or pubkey.startswith("rsa-"):
        raise ValueError(
            "Unsupported SSH key type 'ssh-rsa': Google Colab rejects RSA keys (HTTP 400). "
            "Use an Ed25519 key (ssh-ed25519)."
        )
    return pubkey


def build_ssh_ws_url(proxy_url: str, proxy_token: str, mode: str = "proxy") -> str:
    """Build the Colab `/colab/ssh` WebSocket URL for a runtime proxy URL + token."""
    clean_url = (proxy_url or "").strip()
    if not clean_url:
        raise ValueError("proxy_url is required")
    if not (proxy_token or "").strip():
        raise ValueError("proxy_token is required")

    parsed = urlparse(clean_url)
    if not parsed.netloc:
        raise ValueError(f"Invalid proxy_url (missing host): {proxy_url!r}")

    if parsed.scheme in ("wss", "ws"):
        scheme = parsed.scheme
    elif parsed.scheme == "http":
        scheme = "ws"
    else:
        scheme = "wss"

    safe_mode = mode if mode in VALID_SSH_MODES else "proxy"
    encoded_token = quote(proxy_token.strip(), safe="._-~")
    return (
        f"{scheme}://{parsed.netloc}{SSH_WS_PATH}"
        f"?colab-runtime-proxy-token={encoded_token}"
        f"&colab-client-agent={CLIENT_AGENT_VALUE}"
        f"&colab-client-agent=ssh-mode-{safe_mode}"
    )


def _proxy_connect_kwargs(ws_url: str, proxy_url: Optional[str] = None) -> Dict[str, Any]:
    """Parse optional HTTP/SOCKS proxy into websocket-client connect() kwargs, bypassing loopback."""
    parsed_target = urlparse(ws_url)
    host = (parsed_target.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return {}

    raw_proxy = (
        proxy_url
        or os.environ.get("COLAB2API_PROXY_URL")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    if not raw_proxy:
        return {}

    if "://" not in raw_proxy:
        raw_proxy = "http://" + raw_proxy
    p = urlparse(raw_proxy)
    if not p.hostname:
        return {}

    kwargs: Dict[str, Any] = {
        "http_proxy_host": p.hostname,
        "http_proxy_port": p.port or (1080 if p.scheme.startswith("socks") else 8080),
    }
    if p.scheme in ("socks5", "socks5h"):
        kwargs["proxy_type"] = "socks5h" if p.scheme == "socks5h" else "socks5"
    elif p.scheme == "socks4":
        kwargs["proxy_type"] = "socks4"
    else:
        kwargs["proxy_type"] = "http"

    if p.username is not None:
        kwargs["http_proxy_auth"] = (p.username, p.password or "")
    return kwargs


def connect_ssh_websocket(
    ws_url: str,
    pubkey: str,
    *,
    proxy_url: Optional[str] = None,
    timeout: float = 30.0,
) -> websocket.WebSocket:
    """Open the Colab SSH WebSocket with the required pubkey & client-agent headers."""
    ws = websocket.WebSocket()
    headers = [
        f"{PUBKEY_HEADER}: {pubkey}",
        f"{CLIENT_AGENT_HEADER}: {CLIENT_AGENT_VALUE}",
    ]
    connect_kwargs = _proxy_connect_kwargs(ws_url, proxy_url=proxy_url)
    ws.connect(ws_url, header=headers, timeout=timeout, **connect_kwargs)
    return ws


def _close_quietly(ws: Any) -> None:
    try:
        ws.close()
    except Exception:
        pass


def bridge_websocket_stdio(
    ws: Any,
    *,
    stdin_fd: Optional[int] = None,
    stdout_stream: Optional[BinaryIO] = None,
    read_fn: Optional[Any] = None,
    chunk_size: int = 8192,
) -> int:
    """Bidirectionally bridge raw SSH bytes between stdin/stdout and a connected WebSocket."""
    out = stdout_stream if stdout_stream is not None else sys.stdout.buffer
    if read_fn is None:
        fd = stdin_fd if stdin_fd is not None else sys.stdin.buffer.fileno()
        reader = lambda n: os.read(fd, n)
    else:
        reader = read_fn

    def _stdin_to_ws() -> None:
        try:
            while True:
                data = reader(chunk_size)
                if not data:
                    break
                ws.send_binary(data)
        except (OSError, websocket.WebSocketException, Exception):
            pass
        finally:
            _close_quietly(ws)

    in_thread = threading.Thread(target=_stdin_to_ws, name="ssh-bridge-stdin", daemon=True)
    in_thread.start()

    try:
        while True:
            opcode, frame = ws.recv_data(control_frame=True)
            if opcode == websocket.ABNF.OPCODE_CLOSE:
                break
            if opcode == websocket.ABNF.OPCODE_PING:
                try:
                    ws.pong(frame)
                except Exception:
                    pass
                continue
            if opcode not in DATA_OPCODES:
                continue
            if isinstance(frame, str):
                frame = frame.encode("utf-8")
            if frame:
                out.write(frame)
                out.flush()
    except (websocket.WebSocketException, OSError):
        pass
    finally:
        _close_quietly(ws)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m colab2api.ssh_bridge",
        description="Windows O_BINARY-safe WebSocket-to-stdio SSH ProxyCommand bridge for Google Colab.",
    )
    parser.add_argument("proxy_url", help="Colab runtime proxy base URL (https://...)")
    parser.add_argument("proxy_token", help="Colab runtime proxy JWT token")
    parser.add_argument("pubkey_path", help="Path to Ed25519/ECDSA .pub file (RSA rejected by Colab)")
    parser.add_argument(
        "--mode",
        default="proxy",
        choices=VALID_SSH_MODES,
        help="Colab SSH client-agent mode tag (default: proxy)",
    )
    parser.add_argument(
        "--proxy",
        default=None,
        help="Optional HTTP/SOCKS proxy URL for outbound WebSocket connection",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    configure_binary_stdio()

    try:
        pubkey = load_pubkey(args.pubkey_path)
        ws_url = build_ssh_ws_url(args.proxy_url, args.proxy_token, mode=args.mode)
        ws = connect_ssh_websocket(ws_url, pubkey, proxy_url=args.proxy)
    except Exception as exc:
        sys.stderr.write(f"[colab2api.ssh_bridge] Connection failed: {exc}\n")
        sys.stderr.flush()
        return 1

    return bridge_websocket_stdio(ws)


if __name__ == "__main__":
    raise SystemExit(main())

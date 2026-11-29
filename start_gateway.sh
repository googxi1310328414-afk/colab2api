#!/usr/bin/env bash
# ==============================================================================
# Colab2API — Headless Linux / macOS Production Gateway Launcher
# Supports: foreground & --daemon modes, Python/venv auto-detection,
#           port pre-flight check, /health readiness wait & status banner.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Load .env if present (without overriding explicit shell env vars)
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/.env"
  set +a
fi

HOST="${COLAB2API_HOST:-${HOST:-0.0.0.0}}"
PORT="${COLAB2API_PORT:-${PORT:-7860}}"
DAEMON=0
RELOAD=0
ACTION="start"
PID_FILE="${SCRIPT_DIR}/data/colab2api.pid"
LOG_FILE="${SCRIPT_DIR}/data/colab2api.log"

usage() {
  cat <<'EOF'
Usage: ./start_gateway.sh [options]

Options:
  --host <addr>     Bind address (default: COLAB2API_HOST or 0.0.0.0)
  --port <port>     Listen port (default: COLAB2API_PORT or 7860)
  -d, --daemon      Run in background and log to data/colab2api.log
  --reload          Enable uvicorn auto-reload (foreground development only)
  --status          Check running daemon status and /health endpoint
  --stop            Stop background daemon tracked in data/colab2api.pid
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    -d|--daemon)
      DAEMON=1
      shift
      ;;
    --reload)
      RELOAD=1
      shift
      ;;
    --status)
      ACTION="status"
      shift
      ;;
    --stop)
      ACTION="stop"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      if [[ "$1" =~ ^[0-9]+$ ]]; then
        PORT="$1"
        shift
      else
        echo "[ERROR] Unknown option: $1" >&2
        usage >&2
        exit 1
      fi
      ;;
  esac
done

mkdir -p "${SCRIPT_DIR}/data" "${SCRIPT_DIR}/outputs"

if [[ "${ACTION}" == "stop" ]]; then
  if [[ -f "${PID_FILE}" ]]; then
    PID="$(cat "${PID_FILE}")"
    if kill -0 "${PID}" 2>/dev/null; then
      echo "[Colab2API] Stopping gateway PID ${PID}..."
      kill "${PID}"
      for _ in $(seq 1 20); do
        if ! kill -0 "${PID}" 2>/dev/null; then
          break
        fi
        sleep 0.3
      done
      if kill -0 "${PID}" 2>/dev/null; then
        kill -9 "${PID}" 2>/dev/null || true
      fi
      rm -f "${PID_FILE}"
      echo "[Colab2API] Stopped."
      exit 0
    fi
    rm -f "${PID_FILE}"
  fi
  echo "[Colab2API] No active daemon found."
  exit 0
fi

if [[ "${ACTION}" == "status" ]]; then
  if [[ -f "${PID_FILE}" ]]; then
    PID="$(cat "${PID_FILE}")"
    if kill -0 "${PID}" 2>/dev/null; then
      echo "[Colab2API] Daemon running (PID ${PID})."
    else
      echo "[Colab2API] Stale PID file (${PID} not running)."
    fi
  else
    echo "[Colab2API] No PID file found."
  fi
  if command -v curl >/dev/null 2>&1; then
    if curl -fsS "http://127.0.0.1:${PORT}/health"; then
      echo ""
      exit 0
    fi
  fi
  echo "[Colab2API] Health endpoint http://127.0.0.1:${PORT}/health is not reachable."
  exit 1
fi

# ------------------------------------------------------------------------------
# 1. Detect Python interpreter (.venv -> venv -> conda -> python3 -> python)
# ------------------------------------------------------------------------------
find_python() {
  local candidates=(
    "${COLAB2API_PYTHON:-}"
    "${SCRIPT_DIR}/.venv/bin/python"
    "${SCRIPT_DIR}/venv/bin/python"
    "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}"
    "$(command -v python3 2>/dev/null || true)"
    "$(command -v python 2>/dev/null || true)"
  )
  for py in "${candidates[@]}"; do
    if [[ -n "${py}" && -x "${py}" ]]; then
      echo "${py}"
      return 0
    fi
  done
  return 1
}

PYTHON_BIN="$(find_python || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
  echo "[ERROR] Python 3.11+ not found. Create a venv first:" >&2
  echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# Verify Python version & core dependencies
if ! "${PYTHON_BIN}" -c "import sys, fastapi, uvicorn; assert sys.version_info >= (3, 10)" 2>/dev/null; then
  echo "[ERROR] Missing core dependencies (fastapi/uvicorn) or Python < 3.10 in: ${PYTHON_BIN}" >&2
  echo "  Install with: ${PYTHON_BIN} -m pip install -r requirements.txt" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# 2. Check target port availability
# ------------------------------------------------------------------------------
if ! "${PYTHON_BIN}" - "${HOST}" "${PORT}" <<'PY'
import socket, sys
host = sys.argv[1]
port = int(sys.argv[2])
probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.5)
in_use = s.connect_ex((probe_host, port)) == 0
s.close()
sys.exit(1 if in_use else 0)
PY
then
  echo "[ERROR] Port ${PORT} is already in use on ${HOST}." >&2
  echo "  Choose another port with: ./start_gateway.sh --port 7861" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# 3. Helper: Wait for GET /health == 200 and print ready summary
# ------------------------------------------------------------------------------
wait_for_health() {
  local health_url="http://127.0.0.1:${PORT}/health"
  local max_tries=60
  for ((i = 1; i <= max_tries; i++)); do
    if "${PYTHON_BIN}" - "${health_url}" <<'PY' >/dev/null 2>&1
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=1.5) as resp:
    sys.exit(0 if resp.status == 200 else 1)
PY
    then
      local display_host="${HOST}"
      if [[ "${display_host}" == "0.0.0.0" || "${display_host}" == "::" ]]; then
        display_host="127.0.0.1"
      fi
      local base_url="${COLAB2API_PUBLIC_BASE_URL:-http://${display_host}:${PORT}}"
      base_url="${base_url%/}"
      echo ""
      echo "=================================================================="
      echo "  Colab2API Gateway is LIVE"
      echo "  Web Console : ${base_url}"
      echo "  OpenAI API  : ${base_url}/v1"
      echo "  Gemini API  : ${base_url}/v1beta"
      echo "  MCP Server  : ${base_url}/mcp"
      echo "  Healthcheck : http://127.0.0.1:${PORT}/health"
      if [[ -z "${COLAB2API_ADMIN_PASSWORD:-}" ]]; then
        echo "  [Security]  : COLAB2API_ADMIN_PASSWORD not set. On a non-loopback bind the first"
        echo "                start generates an admin password and prints it once to the gateway"
        echo "                output (daemon mode: ${LOG_FILE}); on loopback only local access works."
      else
        echo "  [Security]  : Admin password protection configured via environment."
      fi
      echo "=================================================================="
      return 0
    fi
    sleep 0.5
  done
  echo "[WARN] Timed out waiting for ${health_url}; inspect logs for details." >&2
  return 1
}

CMD=("${PYTHON_BIN}" "${SCRIPT_DIR}/main.py" "--host" "${HOST}" "--port" "${PORT}")
if [[ "${RELOAD}" -eq 1 && "${DAEMON}" -eq 0 ]]; then
  CMD+=("--reload")
fi

echo "[Colab2API] Python : ${PYTHON_BIN}"
echo "[Colab2API] Bind   : ${HOST}:${PORT}"

if [[ "${DAEMON}" -eq 1 ]]; then
  nohup "${CMD[@]}" >>"${LOG_FILE}" 2>&1 &
  GW_PID=$!
  echo "${GW_PID}" >"${PID_FILE}"
  echo "[Colab2API] Started daemon PID ${GW_PID} (logs: ${LOG_FILE})"
  if ! wait_for_health; then
    if ! kill -0 "${GW_PID}" 2>/dev/null; then
      echo "[ERROR] Gateway process exited early. Last 20 log lines:" >&2
      tail -n 20 "${LOG_FILE}" >&2 || true
      rm -f "${PID_FILE}"
      exit 1
    fi
  fi
  exit 0
fi

# Foreground mode: spawn health announcer in background, exec server cleanly
(wait_for_health || true) &
exec "${CMD[@]}"

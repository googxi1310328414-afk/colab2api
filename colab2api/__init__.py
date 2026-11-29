"""Colab2API — One-click Google Colab GPU Pool & OpenAI-Compatible API Gateway."""

from __future__ import annotations

import os
from pathlib import Path

# Single source of truth for the release version (vX.Y.Z tags must match it; see docs/releases/README.md).
__version__ = "3.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
BASE_DIR = PACKAGE_DIR.parent

_env_data_dir = os.environ.get("COLAB2API_DATA_DIR", "").strip()
DATA_DIR = Path(_env_data_dir).expanduser().resolve() if _env_data_dir else (BASE_DIR / "data")

_env_outputs_dir = os.environ.get("COLAB2API_OUTPUTS_DIR", "").strip()
OUTPUTS_DIR = (
    Path(_env_outputs_dir).expanduser().resolve() if _env_outputs_dir else (BASE_DIR / "outputs")
)

SESSIONS_DIR = DATA_DIR / "sessions"
SCRIPTS_DIR = DATA_DIR / "scripts"
CREDENTIALS_DIR = DATA_DIR / "credentials"
SSH_DIR = DATA_DIR / "ssh"
DEFAULT_DB_PATH = DATA_DIR / "colab2api.db"

for _d in (DATA_DIR, OUTPUTS_DIR, SESSIONS_DIR, SCRIPTS_DIR, CREDENTIALS_DIR, SSH_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if os.name != "nt":
    for _private_dir in (CREDENTIALS_DIR, SSH_DIR):
        try:
            os.chmod(_private_dir, 0o700)
        except OSError:
            pass

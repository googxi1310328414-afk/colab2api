#!/usr/bin/env python3
"""Compose the GitHub release notes the way sub2api does: fixed header + hand-written body + install footer.

The body comes from the annotated tag message when the tag exists and carries one (sub2api's workflow), and
otherwise from `docs/releases/<tag>.md`, which keeps the notes reviewable in a pull request before publishing.

Usage (also handy for a local preview):
    python3 .github/release-tools/build_release_notes.py --tag v3.1.0 \
        --repo owner/colab2api --image ghcr.io/owner/colab2api --output RELEASE_NOTES.md
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]

HEADER = "> Colab GPU Pool & AI Gateway - 将 Google Colab 算力编排成 OpenAI / Gemini / MCP 兼容的 API"

FOOTER = """\
---

## 📥 Installation

**Docker**

```bash
{docker_pulls}
docker run -d --name colab2api -p 7860:7860 \\
  -e COLAB2API_ADMIN_PASSWORD='<强密码>' \\
  -v colab2api-data:/app/data -v colab2api-outputs:/app/outputs \\
  {image}:{version}
# 不传 COLAB2API_ADMIN_PASSWORD 时，首次启动会自动生成管理员密码：docker logs colab2api 查看
```

**Docker Compose / 源码部署**

```bash
git clone --branch {tag} https://github.com/{repo}.git
cd colab2api && cp .env.example .env
docker compose up -d --build        # 或：./start_gateway.sh --daemon
```

**Manual download**：从下方 Assets 下载 `colab2api_{version}.tar.gz`（Windows 用 `.zip`），用 `checksums.txt` 校验后解压，\
`pip install -r requirements.txt`，再运行 `./start_gateway.sh`（Windows 运行 `start_gateway.bat`）。

## 📚 Documentation

- [README（简体中文）](https://github.com/{repo}/blob/{tag}/README_CN.md) · [README (English)](https://github.com/{repo}/blob/{tag}/README.md)
- [部署示例：systemd / Nginx](https://github.com/{repo}/tree/{tag}/deploy)
"""


def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None


def annotated_tag_body(tag: str) -> str:
    """Body of an annotated tag message (subject line dropped, like sub2api); empty for lightweight/missing tags."""
    if (_git("cat-file", "-t", f"refs/tags/{tag}") or "").strip() != "tag":
        return ""
    return (_git("tag", "-l", "--format=%(contents:body)", tag) or "").strip()


def release_body(tag: str, notes_dir: Path) -> str:
    body = annotated_tag_body(tag)
    if body:
        return body
    notes_file = notes_dir / f"{tag}.md"
    if not notes_file.is_file():
        try:
            shown = notes_file.relative_to(ROOT)
        except ValueError:
            shown = notes_file
        raise SystemExit(
            f"error: no release notes for {tag}: add {shown} "
            "or push an annotated tag whose message holds the notes"
        )
    return notes_file.read_text(encoding="utf-8").strip()


def build_notes(*, tag: str, repo: str, image: str, dockerhub_image: str = "", notes_dir: Path) -> str:
    version = tag[1:] if tag.startswith("v") else tag
    pulls = [f"docker pull {image}:{version}"]
    if dockerhub_image:
        pulls.insert(0, f"docker pull {dockerhub_image}:{version}")
    footer = FOOTER.format(
        docker_pulls="\n".join(pulls),
        image=image,
        version=version,
        tag=tag,
        repo=repo,
    )
    return f"{HEADER}\n\n{release_body(tag, notes_dir)}\n\n{footer}"


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True, help="release tag, e.g. v3.1.0")
    parser.add_argument("--repo", required=True, help="owner/name of the GitHub repository")
    parser.add_argument("--image", required=True, help="GHCR image without tag, e.g. ghcr.io/owner/colab2api")
    parser.add_argument("--dockerhub-image", default="", help="optional Docker Hub image without tag")
    parser.add_argument("--notes-dir", default=str(ROOT / "docs" / "releases"))
    parser.add_argument("--output", default="-", help="output file ('-' for stdout)")
    args = parser.parse_args(argv)

    notes = build_notes(
        tag=args.tag,
        repo=args.repo,
        image=args.image,
        dockerhub_image=args.dockerhub_image,
        notes_dir=Path(args.notes_dir).resolve(),
    )
    if args.output == "-":
        sys.stdout.write(notes)
    else:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(notes, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

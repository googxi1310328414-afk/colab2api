"""Release tooling checks: one version source, notes present for it, sub2api-style notes rendering, workflow wiring."""

from __future__ import annotations

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

import yaml

import main
from colab2api import __version__, model_hub

ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = ROOT / "docs" / "releases"
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"


def _load_notes_tool():
    spec = importlib.util.spec_from_file_location(
        "build_release_notes", ROOT / ".github" / "release-tools" / "build_release_notes.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestVersionSource(unittest.TestCase):
    def test_single_version_everywhere(self) -> None:
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$")
        self.assertEqual(main.APP_VERSION, __version__)
        self.assertTrue(model_hub.HUB_USER_AGENT.endswith(f"/{__version__}"))

    def test_current_version_has_release_notes(self) -> None:
        notes = NOTES_DIR / f"v{__version__}.md"
        self.assertTrue(notes.is_file(), f"write {notes.relative_to(ROOT)} before releasing v{__version__}")
        text = notes.read_text(encoding="utf-8")
        headings = re.findall(r"^## (.+)$", text, re.M)
        allowed = ["新增功能", "优化改进", "Bug 修复", "破坏性变更", "升级指南"]
        self.assertTrue(headings, "notes need at least one section")
        self.assertTrue(set(headings) <= set(allowed), headings)
        self.assertEqual(headings, [h for h in allowed if h in headings], "sections keep sub2api's order")
        self.assertFalse(text.lstrip().startswith("#"), "the first line is the one-sentence summary")


class TestReleaseNotesTool(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = _load_notes_tool()

    def test_notes_have_header_body_and_install_footer(self) -> None:
        out = self.tool.build_notes(
            tag=f"v{__version__}",
            repo="owner/colab2api",
            image="ghcr.io/owner/colab2api",
            dockerhub_image="someone/colab2api",
            notes_dir=NOTES_DIR,
        )
        self.assertTrue(out.startswith("> "), "fixed blockquote header first")
        body = (NOTES_DIR / f"v{__version__}.md").read_text(encoding="utf-8").strip()
        self.assertIn(body, out)
        self.assertIn(f"docker pull ghcr.io/owner/colab2api:{__version__}", out)
        self.assertIn(f"docker pull someone/colab2api:{__version__}", out)
        self.assertIn(f"git clone --branch v{__version__} https://github.com/owner/colab2api.git", out)
        self.assertIn(f"colab2api_{__version__}.tar.gz", out)
        self.assertIn("## 📥 Installation", out)
        self.assertIn("## 📚 Documentation", out)
        self.assertNotIn("{", out.split("## 📥 Installation", 1)[1].replace("${", ""), "no unfilled placeholders")

    def test_missing_notes_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                self.tool.build_notes(tag="v99.0.0", repo="o/r", image="ghcr.io/o/r", notes_dir=Path(tmp))
        self.assertIn("no release notes for v99.0.0", str(ctx.exception))


class TestReleaseWorkflow(unittest.TestCase):
    def test_workflow_triggers_jobs_and_permissions(self) -> None:
        wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        triggers = wf.get("on") or wf.get(True)  # YAML 1.1 reads a bare `on` key as boolean True
        self.assertEqual(triggers["push"]["tags"], ["v*"])
        self.assertIn("tag", triggers["workflow_dispatch"]["inputs"])
        self.assertEqual(wf["permissions"], {"contents": "read"})
        jobs = wf["jobs"]
        self.assertEqual(set(jobs), {"prepare", "test", "package", "docker", "release"})
        self.assertEqual(jobs["docker"]["permissions"]["packages"], "write")
        self.assertEqual(jobs["release"]["permissions"]["contents"], "write")
        self.assertEqual(set(jobs["release"]["needs"]), {"prepare", "package", "docker"})
        run_steps = "\n".join(s.get("run", "") for s in jobs["test"]["steps"])
        self.assertIn("unittest discover -s tests", run_steps)


if __name__ == "__main__":
    unittest.main()

"""Model Hub fetch-stability regression tests (no real network).

Covers why the 开源模型广场 used to "randomly" lose sites and how that is fixed:
- transient upstream failures (timeouts, resets, 429/5xx) are retried with backoff; 404 is not retried,
  connect timeouts get a single retry;
- a failed site is never cached (the next search retries it) while live successes are cached per site;
- when a live fetch fails, the last good result for the same query is served (`stale`) instead of the
  curated fallback; `refresh=True` bypasses the fresh cache;
- identical concurrent searches share one upstream request; a site slower than the per-site deadline
  returns `pending` quickly and finishes in the background, filling the cache;
- a site that keeps failing is skipped for a cool-down (circuit breaker) until refreshed;
- ModelScope is filtered by task server-side (image/video searches used to come back nearly empty), and an
  inspection whose file listing failed transiently is not cached;
- `/admin/api/hub/search?refresh=1` reaches the service.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

import httpx

from colab2api import model_hub
from colab2api.db import Database, set_db
from colab2api.model_hub import ModelHubService
from main import create_app
from tests._local_client import local_test_client


class _AsyncFakeClient:
    """Async stand-in for the hub's httpx client; the handler may await (to simulate slow sites)."""

    def __init__(self, handler: Callable[..., Any]) -> None:
        self._handler = handler

    async def __aenter__(self) -> "_AsyncFakeClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def get(self, url: str, params: Optional[Dict[str, Any]] = None, **kwargs: Any) -> httpx.Response:
        return await self._handler("GET", url, params=params, json_body=None)

    async def put(self, url: str, json: Any = None, **kwargs: Any) -> httpx.Response:
        return await self._handler("PUT", url, params=None, json_body=json)


def _resp(method: str, url: str, status: int = 200, *, json_body: Any = None, headers: Optional[Dict[str, str]] = None) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request(method, url), json=json_body, headers=headers)


def _ms_search_body(names: List[str], task: str = "text-generation") -> Dict[str, Any]:
    return {
        "Data": {
            "Model": {
                "Models": [
                    {"Path": "org", "Name": name, "Tasks": [{"Name": task}], "Downloads": 1000 - i}
                    for i, name in enumerate(names)
                ],
                "TotalCount": len(names),
            }
        }
    }


def _hf_rows(ids: List[str]) -> List[Dict[str, Any]]:
    return [{"id": rid, "pipeline_tag": "text-generation", "downloads": 100 - i, "likes": 5, "tags": []} for i, rid in enumerate(ids)]


class _HubTestBase(unittest.TestCase):
    def setUp(self) -> None:
        # Instant retries/backoff so the suite stays fast; delays themselves are not under test here.
        for name, value in (("_HUB_RETRY_BACKOFF_SEC", 0.0), ("_HUB_RETRY_AFTER_CAP_SEC", 0.0)):
            p = patch.object(model_hub, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.calls: List[Dict[str, Any]] = []

    def use_handler(self, handler: Callable[..., Any]) -> None:
        async def recording(method: str, url: str, params: Any = None, json_body: Any = None) -> httpx.Response:
            self.calls.append({"method": method, "url": url, "params": params, "json": json_body})
            return await handler(method, url, params=params, json_body=json_body)

        p = patch.object(model_hub, "_make_hub_client", side_effect=lambda *a, **k: _AsyncFakeClient(recording))
        p.start()
        self.addCleanup(p.stop)

    def calls_to(self, fragment: str) -> int:
        return sum(1 for c in self.calls if fragment in c["url"])


# ---------------------------------------------------------------------------
# 1. Transient failure retries
# ---------------------------------------------------------------------------


class TestHubRetries(_HubTestBase):
    def test_timeouts_and_5xx_are_retried_until_success(self) -> None:
        outcomes = [httpx.ReadTimeout(""), 503]

        async def handler(method, url, params=None, json_body=None):
            if outcomes:
                nxt = outcomes.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                return _resp(method, url, nxt, json_body={"error": "busy"})
            return _resp(method, url, json_body=_hf_rows(["Qwen/Qwen2.5-7B-Instruct"]))

        self.use_handler(handler)
        res = asyncio.run(ModelHubService().search_models(source="huggingface"))
        status = res["sources"]["huggingface"]
        self.assertTrue(status["ok"], status)
        self.assertFalse(status["fallback"])
        self.assertEqual(self.calls_to("huggingface.co/api/models"), 3)
        self.assertEqual(res["items"][0]["repo_id"], "Qwen/Qwen2.5-7B-Instruct")

    def test_rate_limit_retry_after_is_honored(self) -> None:
        answers = [429]

        async def handler(method, url, params=None, json_body=None):
            if answers:
                return _resp(method, url, answers.pop(0), json_body={}, headers={"Retry-After": "120"})
            return _resp(method, url, json_body=_hf_rows(["meta-llama/Llama-3.1-8B-Instruct"]))

        self.use_handler(handler)
        t0 = time.perf_counter()
        res = asyncio.run(ModelHubService().search_models(source="huggingface"))
        self.assertTrue(res["sources"]["huggingface"]["ok"])
        self.assertLess(time.perf_counter() - t0, 5.0, "Retry-After must be capped")
        self.assertEqual(self.calls_to("huggingface.co"), 2)

    def test_not_found_is_not_retried_and_connect_timeout_retried_once(self) -> None:
        async def handler(method, url, params=None, json_body=None):
            if "huggingface.co" in url:
                return _resp(method, url, 404, json_body={"error": "nope"})
            raise httpx.ConnectTimeout("blocked")

        self.use_handler(handler)
        hub = ModelHubService()
        res = asyncio.run(hub.search_models(source="huggingface"))
        self.assertTrue(res["sources"]["huggingface"]["fallback"])
        self.assertEqual(self.calls_to("huggingface.co"), 1)

        res_ms = asyncio.run(hub.search_models(source="modelscope"))
        self.assertTrue(res_ms["sources"]["modelscope"]["fallback"])
        self.assertIn("blocked", res_ms["sources"]["modelscope"]["error"])
        self.assertEqual(self.calls_to("modelscope.cn"), 2, "one connect-timeout retry only")


# ---------------------------------------------------------------------------
# 2. Caching, stale-if-error, refresh, single-flight, deadline & breaker
# ---------------------------------------------------------------------------


class TestHubSearchResilience(_HubTestBase):
    def test_failed_site_is_not_cached_and_recovers_on_next_search(self) -> None:
        state = {"down": True}

        async def handler(method, url, params=None, json_body=None):
            if state["down"]:
                raise httpx.ReadTimeout("")
            return _resp(method, url, json_body=_ms_search_body(["Qwen3-8B", "DeepSeek-R1"]))

        self.use_handler(handler)
        hub = ModelHubService()
        first = asyncio.run(hub.search_models(source="modelscope"))
        self.assertTrue(first["sources"]["modelscope"]["fallback"])

        state["down"] = False
        second = asyncio.run(hub.search_models(source="modelscope"))
        status = second["sources"]["modelscope"]
        self.assertTrue(status["ok"], status)
        self.assertFalse(status["cached"])
        self.assertEqual([c["repo_id"] for c in second["items"]], ["org/Qwen3-8B", "org/DeepSeek-R1"])

    def test_success_is_cached_per_site_and_refresh_bypasses_it(self) -> None:
        async def handler(method, url, params=None, json_body=None):
            return _resp(method, url, json_body=_ms_search_body(["Qwen3-8B"]))

        self.use_handler(handler)
        hub = ModelHubService()
        asyncio.run(hub.search_models(source="modelscope"))
        cached = asyncio.run(hub.search_models(source="modelscope"))
        self.assertTrue(cached["sources"]["modelscope"]["cached"])
        self.assertEqual(self.calls_to("modelscope.cn"), 1)

        refreshed = asyncio.run(hub.search_models(source="modelscope", refresh=True))
        self.assertTrue(refreshed["sources"]["modelscope"]["ok"])
        self.assertFalse(refreshed["sources"]["modelscope"]["cached"])
        self.assertEqual(self.calls_to("modelscope.cn"), 2)

    def test_last_good_results_are_served_when_the_site_fails(self) -> None:
        state = {"down": False}

        async def handler(method, url, params=None, json_body=None):
            if state["down"]:
                raise httpx.RemoteProtocolError("connection reset by peer")
            return _resp(method, url, json_body=_ms_search_body(["Wan2.2-T2V-A14B"], task="text-to-video-synthesis"))

        self.use_handler(handler)
        hub = ModelHubService()
        live = asyncio.run(hub.search_models(source="modelscope", modality="video"))
        self.assertEqual(live["total"], 1)

        # Age the entry past the fresh TTL (it stays within the stale window), then break the site.
        for key, (fetched_at, items) in list(hub._site_results.items()):
            hub._site_results[key] = (fetched_at - 3600, items)
        state["down"] = True
        degraded = asyncio.run(hub.search_models(source="modelscope", modality="video"))
        status = degraded["sources"]["modelscope"]
        self.assertTrue(status["stale"], status)
        self.assertFalse(status["fallback"])
        self.assertGreaterEqual(status["stale_age_sec"], 3600)
        self.assertIn("connection reset", status["error"])
        self.assertEqual([c["repo_id"] for c in degraded["items"]], ["org/Wan2.2-T2V-A14B"])

    def test_identical_concurrent_searches_share_one_request(self) -> None:
        async def handler(method, url, params=None, json_body=None):
            await asyncio.sleep(0.15)
            return _resp(method, url, json_body=_ms_search_body(["Qwen3-8B"]))

        self.use_handler(handler)
        hub = ModelHubService()

        async def scenario():
            return await asyncio.gather(
                hub.search_models(source="modelscope", q="qwen"),
                hub.search_models(source="modelscope", q="qwen"),
            )

        a, b = asyncio.run(scenario())
        self.assertTrue(a["sources"]["modelscope"]["ok"] and b["sources"]["modelscope"]["ok"])
        self.assertEqual(self.calls_to("modelscope.cn"), 1)

    def test_slow_site_answers_by_deadline_and_finishes_in_background(self) -> None:
        async def handler(method, url, params=None, json_body=None):
            if "modelscope.cn" in url:
                await asyncio.sleep(0.6)
                return _resp(method, url, json_body=_ms_search_body(["Qwen3-8B"]))
            return _resp(method, url, json_body=_hf_rows(["Qwen/Qwen2.5-7B-Instruct"]))

        self.use_handler(handler)
        hub = ModelHubService(site_deadline_sec=0.2)

        async def scenario():
            t0 = time.perf_counter()
            first = await hub.search_models(source="all")
            elapsed = time.perf_counter() - t0
            await asyncio.sleep(0.8)
            second = await hub.search_models(source="all")
            return first, elapsed, second

        first, elapsed, second = asyncio.run(scenario())
        self.assertLess(elapsed, 0.5)
        ms_first = first["sources"]["modelscope"]
        self.assertTrue(ms_first["pending"] and ms_first["fallback"], ms_first)
        self.assertTrue(first["sources"]["huggingface"]["ok"], "fast sites are unaffected")
        ms_second = second["sources"]["modelscope"]
        self.assertTrue(ms_second["ok"] and ms_second["cached"], ms_second)
        self.assertEqual(self.calls_to("modelscope.cn"), 1)

    def test_breaker_skips_a_failing_site_until_refresh(self) -> None:
        async def handler(method, url, params=None, json_body=None):
            raise httpx.ReadTimeout("")

        self.use_handler(handler)
        hub = ModelHubService()
        for _ in range(2):
            asyncio.run(hub.search_models(source="modelscope"))
        calls_after_failures = self.calls_to("modelscope.cn")
        self.assertEqual(calls_after_failures, 6, "2 searches x 3 attempts")

        skipped = asyncio.run(hub.search_models(source="modelscope"))
        status = skipped["sources"]["modelscope"]
        self.assertTrue(status["fallback"])
        self.assertIn("暂停", status["error"])
        self.assertEqual(self.calls_to("modelscope.cn"), calls_after_failures, "no request while the breaker is open")

        asyncio.run(hub.search_models(source="modelscope", refresh=True))
        self.assertGreater(self.calls_to("modelscope.cn"), calls_after_failures, "refresh probes the site again")


# ---------------------------------------------------------------------------
# 3. ModelScope task filter & inspect completeness
# ---------------------------------------------------------------------------


class TestModelScopeFetching(_HubTestBase):
    def test_task_filters_are_sent_to_the_search_api(self) -> None:
        async def handler(method, url, params=None, json_body=None):
            return _resp(method, url, json_body=_ms_search_body(["Qwen-Image-2.1"], task="text-to-image-synthesis"))

        self.use_handler(handler)
        hub = ModelHubService()
        asyncio.run(hub.search_models(source="modelscope", modality="image"))
        asyncio.run(hub.search_models(source="modelscope", modality="all"))
        asyncio.run(hub.search_models(source="modelscope", modality="all", q="qwen"))
        bodies = [c["json"] for c in self.calls if c["method"] == "PUT"]
        self.assertEqual(len(bodies), 3)

        image_criterion = bodies[0]["Criterion"][0]
        self.assertEqual(image_criterion["category"], "tasks")
        self.assertEqual(image_criterion["values"], ["text-to-image-synthesis", "image-to-image"])
        self.assertIn("text-to-video-synthesis", bodies[1]["Criterion"][0]["values"], "default browse = generative tasks")
        self.assertNotIn("Criterion", bodies[2], "a free-text query is not task-restricted")

    def test_inspect_is_not_cached_when_file_listing_fails(self) -> None:
        state = {"files_down": True}

        async def handler(method, url, params=None, json_body=None):
            if url.endswith("/repo/files"):
                if state["files_down"]:
                    return _resp(method, url, 503, json_body={})
                return _resp(
                    method,
                    url,
                    json_body={"Data": {"Files": [{"Path": "model.safetensors", "Size": 16 * 1024**3, "Type": "blob"}]}},
                )
            return _resp(method, url, json_body={"Data": {"Name": "Qwen3-8B", "Tasks": [{"Name": "text-generation"}]}})

        self.use_handler(handler)
        hub = ModelHubService()
        first = asyncio.run(hub.inspect_model("https://modelscope.cn/models/Qwen/Qwen3-8B"))
        self.assertIn("文件列表暂时获取失败", first.get("inspect_warning") or "")

        state["files_down"] = False
        second = asyncio.run(hub.inspect_model("https://modelscope.cn/models/Qwen/Qwen3-8B"))
        self.assertEqual(second["weight_bytes"], 16 * 1024**3)
        self.assertIsNone(second.get("inspect_warning"))

        third = asyncio.run(hub.inspect_model("https://modelscope.cn/models/Qwen/Qwen3-8B"))
        self.assertEqual(third["weight_bytes"], 16 * 1024**3)
        meta_calls = sum(1 for c in self.calls if c["url"].endswith("/models/Qwen/Qwen3-8B"))
        self.assertEqual(meta_calls, 2, "the complete result is cached, the partial one was not")


# ---------------------------------------------------------------------------
# 4. Admin API passes refresh through
# ---------------------------------------------------------------------------


class TestHubSearchRefreshParam(unittest.TestCase):
    def test_admin_search_forwards_refresh(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = Database(Path(tmp.name) / "hub.db")
        db.seed_defaults(detect_cli=False, outputs_dir=Path(tmp.name))
        set_db(db)

        seen: List[Dict[str, Any]] = []

        class _FakeHub:
            async def search_models(self, **kwargs: Any) -> Dict[str, Any]:
                seen.append(kwargs)
                return {"items": [], "total": 0, "sources": {}}

        app = create_app(db_path=None, auto_seed=False, detect_cli=False, start_background_loops=False)
        with patch("colab2api.model_hub.get_model_hub", return_value=_FakeHub()):
            with local_test_client(app) as client:
                self.assertEqual(client.get("/admin/api/hub/search").status_code, 200)
                self.assertEqual(
                    client.get("/admin/api/hub/search", params={"refresh": "1", "page": "2", "limit": "96"}).status_code,
                    200,
                )
        self.assertEqual([kw["refresh"] for kw in seen], [False, True])
        self.assertEqual([kw["page"] for kw in seen], [1, 2])
        self.assertEqual([kw["limit"] for kw in seen], [48, 96])


# ---------------------------------------------------------------------------
# 5. Pagination, lightweight expand[], Civitai video/cursor & Ollama library
# ---------------------------------------------------------------------------


class TestHubPaginationAndCatalogScale(_HubTestBase):
    def test_hf_expand_lightweight_and_link_cursor_pagination(self) -> None:
        next_url = "https://huggingface.co/api/models?limit=100&cursor=page2tok"

        async def handler(method, url, params=None, json_body=None):
            if "cursor=page2tok" in url:
                return _resp(method, url, json_body=_hf_rows(["org/Page2ModelA", "org/Page2ModelB"]))
            return _resp(
                method,
                url,
                json_body=_hf_rows(["org/Page1ModelA", "org/Page1ModelB"]),
                headers={"Link": f'<{next_url}>; rel="next"'},
            )

        self.use_handler(handler)
        hub = ModelHubService()
        p1 = asyncio.run(hub.search_models(source="huggingface", limit=48, page=1))
        self.assertTrue(p1["has_more"])
        self.assertEqual(p1["page"], 1)
        self.assertEqual([c["repo_id"] for c in p1["items"]], ["org/Page1ModelA", "org/Page1ModelB"])

        # Verify lightweight `expand[]` is used instead of heavy `full=true`
        p1_params = self.calls[0]["params"]
        self.assertIsInstance(p1_params, list)
        keys = [k for k, _ in p1_params]
        self.assertIn("expand[]", keys)
        self.assertNotIn("full", keys)

        p2 = asyncio.run(hub.search_models(source="huggingface", limit=48, page=2))
        self.assertEqual(p2["page"], 2)
        self.assertFalse(p2["has_more"])
        self.assertEqual([c["repo_id"] for c in p2["items"]], ["org/Page2ModelA", "org/Page2ModelB"])
        self.assertEqual(self.calls[1]["url"], next_url)

    def test_civitai_primary_file_cursor_pagination_and_video_modality(self) -> None:
        def _civ_item(mid: int, name: str, base: str) -> Dict[str, Any]:
            return {
                "id": mid,
                "name": name,
                "type": "Checkpoint",
                "nsfw": False,
                "stats": {"downloadCount": 5000, "thumbsUpCount": 100},
                "creator": {"username": "tester"},
                "modelVersions": [
                    {
                        "id": mid * 10,
                        "baseModel": base,
                        "files": [{"name": f"{name}.safetensors", "primary": True, "sizeKB": 6_000_000}],
                    }
                ],
            }

        async def handler(method, url, params=None, json_body=None):
            if params and params.get("query") == "wan":
                return _resp(
                    method,
                    url,
                    json_body={"items": [_civ_item(9001, "Wan 2.1 Video", "Wan Video")], "metadata": {}},
                )
            if params and params.get("cursor") == "cur-page-2":
                return _resp(
                    method,
                    url,
                    json_body={"items": [_civ_item(2002, "Page2Checkpoint", "SDXL 1.0")], "metadata": {}},
                )
            return _resp(
                method,
                url,
                json_body={
                    "items": [_civ_item(1001, "Page1Checkpoint", "SDXL 1.0")],
                    "metadata": {"nextCursor": "cur-page-2"},
                },
            )

        self.use_handler(handler)
        hub = ModelHubService()
        p1 = asyncio.run(hub.search_models(source="civitai", modality="image", limit=24, page=1))
        self.assertTrue(p1["has_more"])
        self.assertEqual(self.calls[0]["params"].get("primaryFileOnly"), "true")
        self.assertEqual(self.calls[0]["params"].get("period"), "Month")

        p2 = asyncio.run(hub.search_models(source="civitai", modality="image", limit=24, page=2))
        self.assertEqual([c["repo_id"] for c in p2["items"]], ["2002"])
        self.assertEqual(self.calls[1]["params"].get("cursor"), "cur-page-2")

        vid = asyncio.run(hub.search_models(source="civitai", modality="video", limit=24, page=1))
        self.assertEqual(len(vid["items"]), 1)
        self.assertEqual(vid["items"][0]["modality"], "video")

    def test_ollama_live_library_parsing_pagination_and_unsupported_fast_path(self) -> None:
        # Build synthetic official Ollama library HTML with 50 models to test parsing + page 2 slicing
        lis = "".join(
            f'<li><a href="/library/extra-llm-{i}"><p>Synthetic model #{i}</p>'
            f'<span>tools</span><span>8b</span><span>1.{i}M Pulls</span></a></li>'
            for i in range(50)
        )
        html = f"<ul>{lis}</ul>"

        async def handler(method, url, params=None, json_body=None):
            if "ollama.com/library" in url:
                return httpx.Response(200, request=httpx.Request(method, url), text=html)
            return _resp(method, url, 404, json_body={})

        self.use_handler(handler)
        hub = ModelHubService()
        p1 = asyncio.run(hub.search_models(source="ollama", modality="text", limit=36, page=1))
        self.assertEqual(len(p1["items"]), 36)
        self.assertTrue(p1["has_more"])
        self.assertGreaterEqual(p1["sources"]["ollama"].get("total_available", 0), 80)

        p2 = asyncio.run(hub.search_models(source="ollama", modality="text", limit=36, page=2))
        self.assertGreaterEqual(len(p2["items"]), 36)
        self.assertTrue(set(c["id"] for c in p1["items"]).isdisjoint(c["id"] for c in p2["items"]))

        # Fast-path unsupported pairs must emit 0 network calls and mark unsupported_modality=True
        before = len(self.calls)
        civ_txt = asyncio.run(hub.search_models(source="civitai", modality="text"))
        ol_vid = asyncio.run(hub.search_models(source="ollama", modality="video"))
        self.assertEqual(len(self.calls), before)
        self.assertTrue(civ_txt["sources"]["civitai"]["unsupported_modality"])
        self.assertTrue(ol_vid["sources"]["ollama"]["unsupported_modality"])


if __name__ == "__main__":
    unittest.main()

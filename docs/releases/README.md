# 发布流程（Release）

仿照 [sub2api](https://github.com/Wei-Shaw/sub2api/releases)：版本号用 `vX.Y.Z`，发布说明手写中文，由 GitHub Actions（`.github/workflows/release.yml`）自动测试、打包、构建镜像并发布 Release，发布者显示为 `github-actions`。

## 步骤

1. **改版本号**：只改 `colab2api/__init__.py` 里的 `__version__`。`/health`、FastAPI 文档、MCP `serverInfo` 和模型广场 User-Agent 都读取它。
2. **写发布说明**：新建 `docs/releases/vX.Y.Z.md`，结构与 sub2api 一致：
   - 第一行是一句话摘要；
   - 然后按需写 `## 新增功能`、`## 优化改进`、`## Bug 修复`、`## 破坏性变更`、`## 升级指南`（只写适用的小节）；
   - 条目用 `*   ` 开头的中文短句，Bug 写成「修复 …… 的问题」，不写 PR 号和作者。
3. **合并到 `main`** 后任选一种方式发布：
   - GitHub 网页：Actions → Release → Run workflow，填写 tag（例如 `v3.1.0`）。勾选 `dry_run` 时只测试和构建，不推送镜像、不创建 tag 和 Release；
   - 或推送 tag：`git tag -a v3.1.0 -m "Colab2API 3.1.0" && git push origin v3.1.0`。annotated tag 的正文（第一行之后的内容）如果非空，会代替 `docs/releases/v3.1.0.md` 作为发布说明。

## 工作流做了什么

1. 校验 tag 形如 `vX.Y.Z`（可带 `-rc.1` 这类后缀，带后缀时标记为 Pre-release），并且与 `__version__` 一致；tag 已存在但不在当前提交上时直接失败。
2. 运行全部单元测试（`python -W error::ResourceWarning -m unittest discover -s tests`）。
3. 打包 `colab2api_X.Y.Z.tar.gz` / `.zip`（程序、Web 控制台、部署文件、启动脚本、文档），生成 `checksums.txt`（sha256）。
4. 构建 `linux/amd64` + `linux/arm64` 镜像并推送 `ghcr.io/<owner>/colab2api:{X.Y.Z, X.Y, X, latest}`（Pre-release 不更新 `latest`）。仓库配置了 `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN` 两个 secret 时，同时推送到 Docker Hub。
5. 用 `.github/release-tools/build_release_notes.py` 拼出「固定页眉 + 发布说明 + 安装说明页脚」，创建标题为 `Colab2API X.Y.Z` 的 Release，并上传压缩包与校验文件。

本地预览发布说明：

```bash
python3 .github/release-tools/build_release_notes.py --tag v3.1.0 \
  --repo googxi1310328414-afk/colab2api --image ghcr.io/googxi1310328414-afk/colab2api
```

> GHCR 上第一次推送的镜像默认是私有的。如需公开拉取，请在 GitHub 个人主页 → Packages → `colab2api` → Package settings 中把可见性改为 Public。

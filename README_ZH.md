<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/banner-zh-light.svg" />
    <img alt="Antigravity ACP Gateway" src="./assets/banner-zh-light.svg" width="880" />
  </picture>
</p>

<p align="center">
  <a href="./README.md">English</a> &nbsp;&middot;&nbsp;
  <strong>简体中文</strong> &nbsp;&middot;&nbsp;
  <a href="#架构设计">架构设计</a> &nbsp;&middot;&nbsp;
  <a href="#快速开始">快速开始</a> &nbsp;&middot;&nbsp;
  <a href="#客户端配置">客户端配置</a> &nbsp;&middot;&nbsp;
  <a href="#关键环境变量">环境变量</a> &nbsp;&middot;&nbsp;
  <a href="#版本与自动发布">版本发布</a> &nbsp;&middot;&nbsp;
  <a href="./CHANGELOG.md">更新日志</a>
</p>

<p align="center">
  <a href="https://github.com/smxw1/antigravity-acp-gateway/releases"><img src="https://img.shields.io/github/v/release/smxw1/antigravity-acp-gateway?style=flat-square&color=2563eb" alt="最新版本" /></a>
  <a href="https://github.com/smxw1/antigravity-acp-gateway/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/smxw1/antigravity-acp-gateway/ci.yml?style=flat-square&label=CI" alt="CI 状态" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/agy-1.5.26_(零补丁)-0d9488?style=flat-square" alt="官方原版 agy 1.5.26" />
  <img src="https://img.shields.io/badge/APIs-OpenAI_%7C_Anthropic_%7C_Gemini-7c3aed?style=flat-square" alt="OpenAI Anthropic Gemini" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License" /></a>
</p>

---

面向生产部署的 **OpenAI / Anthropic / Gemini** 三协议统一网关，底层直接驱动**未做任何二进制修改的官方 Google Antigravity CLI（`agy acp`）** JSON-RPC 2.0 协议，提供洁净进程隔离、Virtual MCP 挂起工具闭环、多账号轮询池、Headless OAuth 面板与实时用量/额度监控。

## 核心特性

- **三协议原生兼容**：
  - **OpenAI**：`POST /v1/chat/completions`、`GET /v1/models`（支持流式 SSE、思考链 `reasoning_content`、工具调用、多模态图片、自动回传 `usage`）。
  - **Anthropic**：`POST /v1/messages`、`GET /v1/models`（支持 `thinking`、流式 SSE 事件、并行 `tool_use` / `tool_result`）。
  - **Gemini**：`POST /v1beta/models/{model}:generateContent` / `:streamGenerateContent`、`GET /v1beta/models`。
- **官方原版 `agy acp` 洁净隔离（零二进制补丁）**：
  - 直接运行经 SHA-512 校验的官方原版 `agy` 二进制（已实测适配至 `1.5.26`）。
  - 按账号独立隔离 `HOME`、`XDG_*`、`--gemini-dir` 与无内置工具的 `minimal-gateway` 自定义 Agent（`tools: []`，杜绝容器本地命令误执行）。
  - 子进程自动剥离继承的 `GEMINI_*` / `GOOGLE_*` / `GCLOUD_*` / `VERTEX_*` / `CLIPROXYAPI_*` 及网关密钥，强制 `--disable-telemetry`、`--include-default-customizations=false`，并自动协商标准 ACP `systemPrompt` 能力（向下兼容 `_meta.antigravity.systemPrompt.append`）。
- **可热切换的会话缓存与账号粘性（`/panel` 一键切换）**：
  - 内置三套策略预设，无需重启即时生效（`GET/PUT /panel/session-settings`）：**`standard`**（原版轻量 `memory`、关闭粘性）、**`hybrid`**（默认：热内存优先，到期/低内存自动软降级到磁盘 `session/resume` + `prefer` 账号粘性）与 **`pinned`**（固定单会话不关闭：`idle_session_ttl=0`、`tool_wait_timeout=0`，配 `ACP_MAX_IDLE_SESSIONS` 与 Linux `/proc/meminfo` 低内存软降级兜底）。
  - 支持图片滑窗不变的前缀哈希、助手尾空白归一、思考档位原地热切（`set_config_option`）、租户隔离会话键（`X-ACP-Session-Key` / OpenAI `prompt_cache_key` / Anthropic `metadata.user_id`）、零明文 `data/session_index.json` 跨重启持久化，以及客户端 `/compact` 压缩后自动淘汰旧膨胀会话。
- **Virtual MCP 挂起工具闭环**：通过本地回环 `127.0.0.1` Virtual MCP Server 挂起并桥接外部声明的任意函数工具，支持多轮 `tool_call -> tool_result` 完整闭环。
- **多账号池与韧性保护**：
  - 支持多 Google 账号轮询与最小负载调度、按账号独立配置 HTTP/SOCKS5 出站代理（强制回环 `NO_PROXY`）、空闲进程休眠。
  - 双通道识别上游账号停用（JSON-RPC `error.data` 与流式横幅），自动禁用异常槽位并零泄漏无感故障转移。
  - 429 连续重试快速失败与流式首包前状态码透传，方便上游路由/聚合器（如 New-API）切换渠道。
- **内置 Web 控制面板（`/panel`）**：
  - 无构建轻量面板（默认浅色主题，支持深色切换）：账号管理、浏览器/Headless OAuth 授权回调中继、连通测试、单账号发消息测试、官方双窗口额度查询、用量与费用统计、多 API 子令牌签发/吊销、实时日志查看，以及可选的编码客户端提示词清洗（21 条内置 WAF 规则、自定义线性 `O(N)` glob 规则、客户端身份归一、工具 Schema 描述脱敏，面板热生效）。

---

<a id="架构设计"></a>

## 架构设计

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-overview-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/arch-overview-zh-light.svg" />
    <img alt="Antigravity ACP Gateway 系统架构总览" src="./assets/arch-overview-zh-light.svg" width="940" />
  </picture>
</p>

### Virtual MCP 挂起工具闭环与热会话复用

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/seq-tool-loop-zh-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/seq-tool-loop-zh-light.svg" />
    <img alt="Virtual MCP 挂起工具闭环时序图" src="./assets/seq-tool-loop-zh-light.svg" width="940" />
  </picture>
</p>

---

<a id="快速开始"></a>

## 快速开始

### 方式一：Docker Compose 源码构建（推荐）

```bash
git clone https://github.com/smxw1/antigravity-acp-gateway.git
cd antigravity-acp-gateway
cp .env.example .env
# 编辑 .env，务必设置强随机的 ACP_API_KEY（以及可选的 ACP_PANEL_PASSWORD）
mkdir -p ./data/acct_01
chown -R 10001:10001 ./data/acct_01

docker compose up -d --build agw-acp-1
```

服务默认绑定在 `127.0.0.1:8765`（可通过 `.env` 中的 `ACP_PORT_1` 修改）。

### 方式二：拉取预构建多架构镜像（GHCR）

每次打正式版本标签都会自动构建并推送 `linux/amd64` 与 `linux/arm64` 双架构镜像：

```bash
docker pull ghcr.io/smxw1/antigravity-acp-gateway:latest
# 或锁定具体版本：
docker pull ghcr.io/smxw1/antigravity-acp-gateway:v0.3.0
```

### 升级官方 `agy` CLI

首次构建会自动从官方 Manifest 拉取最新并通过 SHA-512 校验的 `agy` 二进制（当前已验证至 `1.5.26`）。已有镜像升级时，传入 `--build-arg AGY_VERSION=<版本号>` 即可跳过该层缓存并保留底层 `apt` 缓存：

```bash
docker compose build --build-arg AGY_VERSION=1.5.26 agw-acp-1
docker compose up -d agw-acp-1
```

如需严格锁定二进制摘要，可同时传入 `--build-arg AGY_EXPECTED_SHA512=<128位hex>`。

### 登录 Google 账号

- **方式 A（推荐，Web 面板）**：访问 `http://127.0.0.1:8765/panel`，使用 `ACP_PANEL_PASSWORD`（未设置时同 `ACP_API_KEY`）登录后，在「账号管理」点击「添加并登录账号」，按引导完成 OAuth 授权。
- **方式 B（命令行 Headless 登录）**：
  ```bash
  docker compose run --rm agw-acp-1 /app/scripts/login_account.sh
  ```

### 裸机安装（Python 3.11+）与 systemd

前提：本机已安装官方 `agy` CLI 并在 `PATH` 中（或通过 `AGY_BIN` 指定绝对路径）。

```bash
pip install -r requirements.txt
export ACP_API_KEY="replace-with-strong-secret"
python -m agw_acp
```

Linux systemd 部署模板见 [deploy/agw-acp-gateway.service](./deploy/agw-acp-gateway.service)。

---

<a id="客户端配置"></a>

## 客户端配置

### Claude Code

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8765"
export ANTHROPIC_API_KEY="your-api-key"
export ANTHROPIC_MODEL="gemini-4-carbon-low"
claude
```

### Codex CLI (`~/.codex/config.toml`)

```toml
model = "gemini-4-carbon"
model_reasoning_effort = "low"
model_provider = "antigravity"

[model_providers.antigravity]
name = "Antigravity ACP Gateway"
base_url = "http://127.0.0.1:8765/v1"
env_key = "ACP_API_KEY"
wire_api = "responses"
```

> `POST /v1/responses` 原生支持无状态完整 `input` 列表（流式 SSE 与非流式 JSON）、`instructions`、`tools` / `function_call_output`、`reasoning.effort`、`text.format` 与 `prompt_cache_key` 会话复用（`previous_response_id` 与 `conversation` 会显式返回 HTTP `400`）。

### 直接 HTTP 调用示例

```bash
# OpenAI Chat Completions
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $ACP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gemini-4-carbon-low","messages":[{"role":"user","content":"Hello!"}]}'

# Anthropic Messages
curl -s http://127.0.0.1:8765/v1/messages \
  -H "x-api-key: $ACP_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model":"claude-sonnet-5-5-low","max_tokens":1024,"messages":[{"role":"user","content":"Hello!"}]}'

# Gemini GenerateContent
curl -s "http://127.0.0.1:8765/v1beta/models/gemini-4-carbon-low:generateContent" \
  -H "x-goog-api-key: $ACP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"contents":[{"role":"user","parts":[{"text":"Hello!"}]}]}'
```

---

<a id="关键环境变量"></a>

## 关键环境变量

完整列表见 [.env.example](./.env.example)：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `ACP_API_KEY` | *(必填)* | API 主密钥（支持 `Authorization: Bearer`、`x-api-key`、`x-goog-api-key`） |
| `ACP_PANEL_PASSWORD` | 同 `ACP_API_KEY` | Web 控制面板独立登录密码 |
| `ACP_SESSION_PROFILE` | `hybrid` | 可热切换预设：`standard` / `hybrid` / `pinned` |
| `ACP_SESSION_REUSE` | `hybrid` | 多轮会话复用：`hybrid`（内存 &rarr; 磁盘 `resume`）/ `memory` / `resume` / `off` |
| `ACP_IDLE_SESSION_TTL` | `180` | 热内存 `IDLE` 保活秒数（**`0` = 不主动超时关闭**） |
| `ACP_RESUME_SESSION_TTL` | `86400` | 磁盘 `session/resume` 恢复索引有效期（秒） |
| `ACP_TOOL_WAIT_TIMEOUT` | `300` | 挂起工具等待超时秒数（`0` = 关闭超时强杀） |
| `ACP_ACCOUNT_STICKY_MODE` | `prefer` | 多轮账号粘性：`prefer` / `strict` / `off` |
| `ACP_MAX_IDLE_SESSIONS` | `0` | 最大常驻 `IDLE` 会话数（`0` = 跟随 `ACP_MAX_SESSIONS`） |
| `ACP_MIN_AVAILABLE_MEMORY_MIB` | `512` | Linux 可用内存软降级水位（MiB，`0` = 关闭） |
| `ACP_ALLOW_THOUGHT_INPLACE_SWITCH` | `true` | 中途切 `thought_level` 时原地 `set_config_option`，不重建会话 |
| `ACP_PERSIST_SESSION_INDEX` | `true` | 零明文持久化哈希/粘性索引到 `data/session_index.json` |
| `ACP_RETIRE_ON_COMPACTION` | `true` | 客户端 `/compact` 导致历史骤缩时自动淘汰旧膨胀会话 |
| `ACP_DEFAULT_MODEL` | `gemini-4-carbon` | 默认上游模型 |
| `ACP_DEFAULT_THOUGHT_LEVEL` | `low` | 默认思考档位（`low` / `medium` / `high` / `xhigh`） |
| `ACP_ONESHOT_TOOL_NAMES` | *(空)* | 可选：返回 `tool_calls` 后立即释放的一次性工具名列表（逗号分隔） |
| `ACP_MAX_SESSIONS` | `200` | 并发 ACP 会话上限（支持 `auto` 按可用内存估算） |
| `ACP_MAX_429_RETRIES` | `2` | 单账号连续 429 重试快速失败阈值（`0` 关闭） |
| `ACP_WAF_REWRITE` | `true` | 是否开启编码客户端触发词规范化（面板可热切换） |
| `ACP_CLIENT_IDENTITY_MODE` | `rewrite` | 客户端身份改写：`rewrite` / `off`（面板可热切换） |
| `ACP_SANITIZE_TOOLS_DESCRIPTION` | `true` | 是否清洗工具及 JSON Schema 描述（面板可热切换） |
| `ACP_TRUSTED_PROXY_IPS` | *(空)* | 反向代理可信 IP/CIDR 列表，留空不信任 `X-Forwarded-For` |

---

### 客户端压缩（`/compact`）与 Token 计费说明

上游 `agy acp` 会话 transcript 是只追加（append-only）的，网关**绝不会**在前缀失配时把压缩后的摘要硬追加到旧 `session_id`（否则会上游实扣 `旧历史 + 新摘要`）。通过严格前缀校验检测到压缩骤缩后，在 `ACP_RETIRE_ON_COMPACTION=true` 下会自动关闭过时的膨胀 `IDLE` 会话，并在**同一粘性账号**上新建干净会话：压缩当轮仅按压缩后的摘要冷输入计费，下一轮起继续基于新摘要增量命中缓存。若未在客户端压缩而 `agy` 自身触发内部 checkpoint，计费仍以 `agy` 返回的真实上游用量为准。

> 说明：本地常驻不关会话可彻底避免 `trajectory_id` 变更、全量历史重传与 `session/new` 冷启动延迟，但 Google 服务端隐式 KV 缓存仍受上游回收窗口制约；网关不会伪造静默心跳 prompt 去强保缓存。

---

<a id="版本与自动发布"></a>

## 版本与自动发布

本项目遵循 [语义化版本 (SemVer)](https://semver.org/lang/zh-CN/)，`agw_acp/__init__.py`、`pyproject.toml` 与 [CHANGELOG.md](./CHANGELOG.md) 保持严格同步。

```bash
# 校验版本号一致性
python scripts/bump_version.py --check

# 一键升级版本号（可选同时更新 Dockerfile / compose / .env.example 中的默认 AGY_VERSION）
python scripts/bump_version.py 0.2.1 --agy 1.5.27

# 提交并推送带注释标签，自动触发 CI、多架构 GHCR 镜像构建与 GitHub Release
git add -A && git commit -m "chore(release): v0.2.1"
git tag -a v0.2.1 -m "Release v0.2.1"
git push origin main --follow-tags
```

推送 `vX.Y.Z` 标签后，[.github/workflows/release.yml](./.github/workflows/release.yml) 会自动校验版本号与全量 `pytest`，构建 `.whl` / 源码包与 `SHA256SUMS.txt`，推送 `linux/amd64` + `linux/arm64` 镜像至 GHCR，并从 `CHANGELOG.md` 提取对应版本说明发布 GitHub Release。

---

## 本地测试

```bash
pip install -e ".[dev]"
python -B -m pytest -v -p no:cacheprovider
```

所有测试基于内置的独立 Mock ACP 进程（`tests/mock_agy_acp.py`），无需联网或真实 Google 账号即可完成全量回归。

## 安全提示

- 切勿将 `.env` 或 `data/` 目录提交到版本库（已在 [.gitignore](./.gitignore) 中排除）。
- 若需公网暴露控制面板或 API，务必通过 HTTPS 反向代理转发，并配置高强度 `ACP_API_KEY` 与独立 `ACP_PANEL_PASSWORD`。

## License

[MIT](./LICENSE)

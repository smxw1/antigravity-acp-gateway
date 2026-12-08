# Antigravity ACP Gateway

面向生产部署的 **OpenAI / Anthropic / Gemini** 三协议统一网关，底层直接驱动官方未改动的 Google Antigravity CLI（`agy acp`）JSON-RPC 2.0 协议，提供干净进程隔离、虚拟 MCP 工具桥接、多账号轮询池、Headless OAuth 面板与实时用量/额度监控。

## 核心特性

- **三协议原生兼容**：
  - OpenAI：`POST /v1/chat/completions`、`POST /v1/responses`、`GET /v1/models`（支持流式 SSE、思考链 `reasoning_content`、工具调用、多模态图片、自动回传 `usage`）
  - Anthropic：`POST /v1/messages`、`GET /v1/models`（支持 `thinking`、流式 SSE 事件、并行 `tool_use` / `tool_result`）
  - Gemini：`POST /v1beta/models/{model}:generateContent` / `:streamGenerateContent`、`GET /v1beta/models`
- **官方 `agy acp` 干净隔离**：
  - 按账号独立隔离 `HOME`、`XDG_*`、`--gemini-dir` 与无内置工具的 `minimal-gateway` 自定义 Agent（`tools: []`，杜绝容器本地命令误执行）。
  - 子进程自动剥离继承的 `GEMINI_*` / `GOOGLE_*` / `GCLOUD_*` / `VERTEX_*` / `CLIPROXYAPI_*` 及网关密钥，强制禁用遥测与默认全局定制项（`--disable-telemetry`、`--include-default-customizations=false`），并自动协商标准 ACP `systemPrompt` 能力（向下兼容 `_meta.antigravity.systemPrompt.append`）。
- **多轮原生会话复用**：支持 `ACP_SESSION_REUSE=memory`（热内存复用，默认）、`resume`（磁盘 `session/resume` 跨进程恢复）与 `off`（无状态单轮）。
- **虚拟 MCP 工具闭环**：通过本地回环 `127.0.0.1` Virtual MCP Server 挂起并桥接外部声明的任意函数工具，支持多轮 `tool_call -> tool_result` 完整闭环。
- **多账号池与韧性保护**：
  - 支持多 Google 账号轮询与最小负载调度、按账号独立配置出站代理（强制回环 `NO_PROXY`）、空闲进程休眠。
  - 双通道识别上游账号停用（JSON-RPC `error.data` 与流式横幅），自动禁用异常槽位并零泄漏无感故障转移。
  - 429 连续重试快速失败与流式首包前状态码透传，方便上游路由/聚合器（如 New-API）切换渠道。
- **Web 控制面板**：
  - 内置无构建轻量面板（默认浅色主题，支持深色切换）：账号管理、浏览器/Headless OAuth 授权回调中继、连通测试、单账号发消息测试、官方双窗口额度查询、用量与费用统计、多 API 子令牌签发/吊销、实时日志查看。
  - 可选的编码客户端提示词清洗（热生效）：内置 21 条常见编码 CLI 触发词规范化规则、自定义线性 `O(N)` glob 规则、客户端身份改写及工具 Schema 描述脱敏（可一键关闭透传）。

---

## 快速开始（Docker Compose）

### 1. 准备配置与数据目录

```bash
git clone https://github.com/smxw1/antigravity-acp-gateway.git
cd antigravity-acp-gateway
cp .env.example .env
# 编辑 .env，务必设置强随机的 ACP_API_KEY（以及可选的 ACP_PANEL_PASSWORD）
mkdir -p ./data/acct_01
chown -R 10001:10001 ./data/acct_01
```

### 2. 构建并启动服务

```bash
docker compose up -d --build agw-acp-1
```

服务默认绑定在 `127.0.0.1:8765`（可通过 `.env` 中的 `ACP_PORT_1` 修改）。

### 升级官方 `agy` CLI

首次构建会自动从官方 Manifest 拉取最新并通过 SHA-512 校验的 `agy` 二进制（当前已验证至 `1.5.26`）。已有镜像升级时，通过 `--build-arg AGY_VERSION=<版本号>` 即可跳过该层缓存并保留底层 `apt` 缓存：

```bash
docker compose build --build-arg AGY_VERSION=1.5.26 agw-acp-1
docker compose up -d agw-acp-1
```

如需严格锁定二进制摘要，可同时传入 `--build-arg AGY_EXPECTED_SHA512=<128位hex>`。

### 3. 登录 Google 账号

- **方式 A（推荐，Web 面板）**：访问 `http://127.0.0.1:8765/panel`，使用 `ACP_PANEL_PASSWORD`（未设置时为 `ACP_API_KEY`）登录后，在「账号管理」点击「添加并登录账号」，按引导完成 OAuth 授权。
- **方式 B（命令行 Headless 登录）**：
  ```bash
  docker compose run --rm agw-acp-1 /app/scripts/login_account.sh
  ```

---

## 裸机安装（Python 3.11+）

前提：本机已安装官方 `agy` CLI 并在 `PATH` 中（或通过 `AGY_BIN` 指定绝对路径）。

```bash
pip install -r requirements.txt
export ACP_API_KEY="replace-with-strong-secret"
python -m agw_acp
```

Linux systemd 部署模板见 [deploy/agw-acp-gateway.service](deploy/agw-acp-gateway.service)。

---

## API 调用示例

### OpenAI Chat Completions

```bash
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $ACP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-4-carbon-low",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Anthropic Messages

```bash
curl -s http://127.0.0.1:8765/v1/messages \
  -H "x-api-key: $ACP_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-5-5-low",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### Gemini GenerateContent

```bash
curl -s "http://127.0.0.1:8765/v1beta/models/gemini-4-carbon-low:generateContent" \
  -H "x-goog-api-key: $ACP_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "contents": [{"role": "user", "parts": [{"text": "Hello!"}]}]
  }'
```

---

## 关键环境变量

完整列表见 [.env.example](.env.example)：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `ACP_API_KEY` | *(必填)* | API 主密钥（支持 `Authorization: Bearer`、`x-api-key`、`x-goog-api-key`） |
| `ACP_PANEL_PASSWORD` | 同 `ACP_API_KEY` | Web 控制面板独立登录密码 |
| `ACP_SESSION_REUSE` | `memory` | 多轮会话复用模式：`memory` / `resume` / `off` |
| `ACP_IDLE_SESSION_TTL` | `180` | `memory` 模式下空闲会话保活秒数 |
| `ACP_DEFAULT_MODEL` | `gemini-4-carbon` | 默认上游模型 |
| `ACP_DEFAULT_THOUGHT_LEVEL` | `low` | 默认思考档位（`low` / `medium` / `high` / `xhigh`） |
| `ACP_MAX_SESSIONS` | `200` | 并发 ACP 会话上限（支持 `auto` 按可用内存估算） |
| `ACP_MAX_429_RETRIES` | `2` | 单账号连续 429 重试快速失败阈值（`0` 关闭） |
| `ACP_WAF_REWRITE` | `true` | 是否开启编码客户端触发词规范化（面板可热切换） |
| `ACP_CLIENT_IDENTITY_MODE` | `rewrite` | 客户端身份改写：`rewrite` / `off`（面板可热切换） |
| `ACP_SANITIZE_TOOLS_DESCRIPTION` | `true` | 是否清洗工具及 JSON Schema 描述（面板可热切换） |
| `ACP_TRUSTED_PROXY_IPS` | *(空)* | 反向代理可信 IP/CIDR 列表，留空不信任 `X-Forwarded-For` |

---

## 本地测试

```bash
pip install -e ".[dev]"
python -B -m pytest -v
```

所有测试基于内置的独立 Mock ACP 进程（`tests/mock_agy_acp.py`），无需联网或真实账号即可完整验证协议转换、多账号故障转移、挂起工具调用、OAuth 回调与面板接口。

## 安全提示

- 切勿将 `.env` 或 `data/` 目录提交到版本库（已在 `.gitignore` 中排除）。
- 若需公网暴露控制面板或 API，务必通过 HTTPS 反向代理转发，并配置高强度 `ACP_API_KEY` 与独立 `ACP_PANEL_PASSWORD`。

## License

[MIT](LICENSE)

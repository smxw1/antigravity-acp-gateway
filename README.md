<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/banner-light.svg" />
    <img alt="Antigravity ACP Gateway" src="./assets/banner-light.svg" width="880" />
  </picture>
</p>

<p align="center">
  <strong>English</strong> &nbsp;&middot;&nbsp;
  <a href="./README_ZH.md">简体中文</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#client-setup">Client Setup</a> &nbsp;&middot;&nbsp;
  <a href="#configuration">Configuration</a> &nbsp;&middot;&nbsp;
  <a href="#versioning--releases">Releases</a> &nbsp;&middot;&nbsp;
  <a href="./CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="https://github.com/smxw1/antigravity-acp-gateway/releases"><img src="https://img.shields.io/github/v/release/smxw1/antigravity-acp-gateway?style=flat-square&color=2563eb" alt="Latest Release" /></a>
  <a href="https://github.com/smxw1/antigravity-acp-gateway/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/smxw1/antigravity-acp-gateway/ci.yml?style=flat-square&label=CI" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/agy-1.5.26_(Zero_Patch)-0d9488?style=flat-square" alt="Official agy 1.5.26 Zero Patch" />
  <img src="https://img.shields.io/badge/APIs-OpenAI_%7C_Anthropic_%7C_Gemini-7c3aed?style=flat-square" alt="OpenAI Anthropic Gemini" />
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-16a34a?style=flat-square" alt="MIT License" /></a>
</p>

---

Production-ready **OpenAI / Anthropic / Gemini** unified API gateway driven directly by the **unmodified official Google Antigravity CLI (`agy acp`)** JSON-RPC 2.0 protocol — zero binary patching, clean-room per-account isolation, suspended Virtual MCP tool loops, multi-account failover, and a zero-build Web Control Panel.

## Key Features

- **Native 3-Protocol Compatibility**:
  - **OpenAI**: `POST /v1/chat/completions`, `GET /v1/models` (SSE streaming, `reasoning_content`, tool calls, multimodal images, accurate `usage`).
  - **Anthropic**: `POST /v1/messages`, `GET /v1/models` (`thinking` blocks, SSE event framing, parallel `tool_use` / `tool_result`).
  - **Gemini**: `POST /v1beta/models/{model}:generateContent` & `:streamGenerateContent`, `GET /v1beta/models`.
- **Clean-Room Official `agy acp` Isolation (Zero Binary Patch)**:
  - Runs the official SHA-512 verified `agy` binary unmodified (verified through `1.5.26`).
  - Isolates `HOME`, `XDG_*`, and `--gemini-dir` per account using a `minimal-gateway` custom agent (`tools: []` so built-in shell/file tools can never execute on the host).
  - Scrubs inherited `GEMINI_*` / `GOOGLE_*` / `GCLOUD_*` / `VERTEX_*` / `CLIPROXYAPI_*` and gateway secrets from worker environments, enforces `--disable-telemetry` and `--include-default-customizations=false`, and negotiates standard ACP `systemPrompt` capability with fallback to `_meta.antigravity.systemPrompt.append`.
- **Switchable Session Caching & Account Stickiness (Hot-Toggleable in `/panel`)**:
  - Three built-in profiles switchable live with zero restart (`GET/PUT /panel/session-settings`): **`standard`** (original lightweight `memory` reuse, sticky `off`), **`hybrid`** (default: warm RAM reuse demoting seamlessly to disk `session/resume` + `prefer` account stickiness), and **`pinned`** (resident single-session mode with `idle_session_ttl=0` and `tool_wait_timeout=0`, bounded by `ACP_MAX_IDLE_SESSIONS` and Linux `/proc/meminfo` low-memory soft demotion).
  - Image-window-invariant prefix hashing, trailing assistant whitespace normalization, in-place `thought_level` hot switching (`set_config_option`), tenant-scoped session keys (`X-ACP-Session-Key` / OpenAI `prompt_cache_key` / Anthropic `metadata.user_id`), zero-plaintext disk persistence (`data/session_index.json`), and automatic retirement of obsolete bloated sessions after client-side `/compact`.
- **Suspended Virtual MCP Tool Loop**: Bridges arbitrary client-declared functions over loopback `127.0.0.1`, parking the ACP turn in `SUSPENDED_TOOL` until the client posts `tool_result`.
- **Multi-Account Pool & Resilience**:
  - Round-robin and least-load routing, per-account HTTP/SOCKS5 outbound proxies (with forced loopback `NO_PROXY`), and idle process hibernation.
  - Dual-channel upstream ToS-disabled detection (JSON-RPC `error.data` + streaming banner) with automatic slot disablement and seamless failover.
  - Consecutive HTTP 429 fast-fail and pre-header status relay for clean upstream aggregator routing (e.g., New-API).
- **Built-in Web Console (`/panel`)**:
  - Zero-build light/dark console: account management, browser & headless OAuth callback relay, connectivity & per-account message tests, official dual-window quota monitor, usage & cost analytics, multi-token API key issuance/revocation, live logs, and optional hot-reloaded coding-CLI prompt hygiene (21 built-in WAF rules, custom linear `O(N)` glob rules, client identity normalization, and JSON Schema description scrubbing).

---

<a id="architecture"></a>

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/arch-overview-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/arch-overview-light.svg" />
    <img alt="Antigravity ACP Gateway Architecture" src="./assets/arch-overview-light.svg" width="940" />
  </picture>
</p>

### Virtual MCP Suspended Tool Loop & Warm Session Reuse

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/seq-tool-loop-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/seq-tool-loop-light.svg" />
    <img alt="Virtual MCP Suspended Tool Loop Sequence" src="./assets/seq-tool-loop-light.svg" width="940" />
  </picture>
</p>

---

<a id="quick-start"></a>

## Quick Start

### Option A: Docker Compose (Build from Source)

```bash
git clone https://github.com/smxw1/antigravity-acp-gateway.git
cd antigravity-acp-gateway
cp .env.example .env
# Edit .env and set a strong ACP_API_KEY (and optional ACP_PANEL_PASSWORD)
mkdir -p ./data/acct_01
chown -R 10001:10001 ./data/acct_01

docker compose up -d --build agw-acp-1
```

By default the gateway listens on `127.0.0.1:8765` (customize via `ACP_PORT_1` in `.env`).

### Option B: Prebuilt Multi-Arch Container Image (GHCR)

Tagged releases automatically publish `linux/amd64` and `linux/arm64` images to GitHub Container Registry:

```bash
docker pull ghcr.io/smxw1/antigravity-acp-gateway:latest
# Or pin a specific release tag:
docker pull ghcr.io/smxw1/antigravity-acp-gateway:v0.3.0
```

### Upgrading Official `agy` CLI

Fresh Docker builds automatically fetch the latest official SHA-512 verified `agy` binary (currently verified on `1.5.26`). To refresh `agy` in an existing image without clearing the `apt` layer cache:

```bash
docker compose build --build-arg AGY_VERSION=1.5.26 agw-acp-1
docker compose up -d agw-acp-1
```

To strictly pin a specific binary digest, also pass `--build-arg AGY_EXPECTED_SHA512=<128-char-hex>`.

### Signing In a Google Account

- **Web Console (Recommended)**: Open `http://127.0.0.1:8765/panel`, sign in with `ACP_PANEL_PASSWORD` (defaults to `ACP_API_KEY`), and click **Add & Sign In Account** to complete browser or headless OAuth callback relay.
- **CLI Headless Login**:
  ```bash
  docker compose run --rm agw-acp-1 /app/scripts/login_account.sh
  ```

### Bare-Metal Python 3.11+ & systemd

Prerequisite: official `agy` CLI available on `PATH` (or via `AGY_BIN`).

```bash
pip install -r requirements.txt
export ACP_API_KEY="replace-with-strong-secret"
python -m agw_acp
```

See [deploy/agw-acp-gateway.service](./deploy/agw-acp-gateway.service) for a production Linux systemd unit.

---

<a id="client-setup"></a>

## Client Setup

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

> `POST /v1/responses` supports stateless full `input` lists (streaming SSE and non-streaming JSON), `instructions`, `tools` / `function_call_output`, `reasoning.effort`, `text.format`, and `prompt_cache_key` session reuse (`previous_response_id` and `conversation` return HTTP `400`).

### Direct HTTP Examples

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

<a id="configuration"></a>

## Configuration

Full reference in [.env.example](./.env.example):

| Variable | Default | Description |
| --- | --- | --- |
| `ACP_API_KEY` | *(required)* | Master API key (`Authorization: Bearer`, `x-api-key`, `x-goog-api-key`) |
| `ACP_PANEL_PASSWORD` | same as `ACP_API_KEY` | Dedicated password for `/panel` Web Console |
| `ACP_SESSION_PROFILE` | `hybrid` | Hot-switchable preset: `standard` / `hybrid` / `pinned` |
| `ACP_SESSION_REUSE` | `hybrid` | Cross-turn reuse: `hybrid` (RAM &rarr; disk `resume`) / `memory` / `resume` / `off` |
| `ACP_IDLE_SESSION_TTL` | `180` | Idle RAM keep-alive seconds (`0` = never close `IDLE` sessions by timer) |
| `ACP_RESUME_SESSION_TTL` | `86400` | Disk `session/resume` index TTL in seconds |
| `ACP_TOOL_WAIT_TIMEOUT` | `300` | Suspended tool-wait timeout seconds (`0` = disable expiry timer) |
| `ACP_ACCOUNT_STICKY_MODE` | `prefer` | Multi-turn account stickiness: `prefer` / `strict` / `off` |
| `ACP_MAX_IDLE_SESSIONS` | `0` | Cap on resident `IDLE` sessions (`0` = share `ACP_MAX_SESSIONS`) |
| `ACP_MIN_AVAILABLE_MEMORY_MIB` | `512` | Linux `MemAvailable` soft-demotion watermark in MiB (`0` = off) |
| `ACP_ALLOW_THOUGHT_INPLACE_SWITCH` | `true` | Switch `thought_level` in place via `set_config_option` without cold rebuild |
| `ACP_PERSIST_SESSION_INDEX` | `true` | Persist zero-plaintext hash/stickiness index to `data/session_index.json` |
| `ACP_RETIRE_ON_COMPACTION` | `true` | Retire obsolete bloated session when client compaction shrinks history |
| `ACP_DEFAULT_MODEL` | `gemini-4-carbon` | Default upstream model |
| `ACP_DEFAULT_THOUGHT_LEVEL` | `low` | Default thinking tier (`low` / `medium` / `high` / `xhigh`) |
| `ACP_ONESHOT_TOOL_NAMES` | *(empty)* | Optional comma-separated tools released immediately after `tool_calls` |
| `ACP_MAX_SESSIONS` | `200` | Concurrent ACP session ceiling (supports `auto`) |
| `ACP_MAX_429_RETRIES` | `2` | Consecutive HTTP 429 retries before fast-failing (`0` disables) |
| `ACP_WAF_REWRITE` | `true` | Optional coding-CLI WAF trigger normalization (hot-toggleable in panel) |
| `ACP_CLIENT_IDENTITY_MODE` | `rewrite` | Client identity normalization: `rewrite` / `off` (hot-toggleable) |
| `ACP_SANITIZE_TOOLS_DESCRIPTION` | `true` | Scrub tool & JSON Schema descriptions (hot-toggleable) |
| `ACP_TRUSTED_PROXY_IPS` | *(empty)* | Trusted reverse-proxy IPs/CIDRs for `X-Forwarded-For` |

---

### Client Compaction & Token Accounting

Because upstream `agy acp` transcripts are append-only, this gateway **never** appends a compacted summary onto an unmatching older `session_id` (which would charge `old_history + summary`). Instead, strict prefix verification detects the divergence, `ACP_RETIRE_ON_COMPACTION=true` retires the obsolete bloated `IDLE` session, and a clean session starts on the same sticky account — billed only on the compacted summary on that turn and cached incrementally from the next turn onward. When `agy` triggers its own internal checkpoint while client history stays contiguous, gateway billing reflects authoritative token counts returned by `agy`.

> Note: Keeping an ACP session resident locally avoids trajectory UUID churn, full-history replay, and `session/new` cold-start latency, while Google's server-side implicit KV prompt cache remains governed by upstream retention windows. No synthetic keepalive prompts are ever sent.

---

<a id="versioning--releases"></a>

## Versioning & Releases

This project follows [Semantic Versioning](https://semver.org/) with a synchronized version across `agw_acp/__init__.py`, `pyproject.toml`, and [CHANGELOG.md](./CHANGELOG.md).

```bash
# Verify version consistency across files
python scripts/bump_version.py --check

# Bump gateway version (and optionally refresh default AGY_VERSION across Docker/Compose/.env.example)
python scripts/bump_version.py 0.2.1 --agy 1.5.27

# Commit and push annotated tag to trigger automated CI, GHCR multi-arch images, and GitHub Release
git add -A && git commit -m "chore(release): v0.2.1"
git tag -a v0.2.1 -m "Release v0.2.1"
git push origin main --follow-tags
```

Pushing a `vX.Y.Z` tag runs [.github/workflows/release.yml](./.github/workflows/release.yml): verifies version parity & full `pytest`, builds `.whl` / `.tar.gz` + `SHA256SUMS.txt`, publishes multi-arch `linux/amd64` + `linux/arm64` images to GHCR, and creates the GitHub Release from `CHANGELOG.md`.

---

## Local Testing

```bash
pip install -e ".[dev]"
python -B -m pytest -v -p no:cacheprovider
```

All tests run against the built-in mock ACP subprocess (`tests/mock_agy_acp.py`) — no network access or Google account required.

## Security Notes

- Never commit `.env` or `data/` directories (excluded in [.gitignore](./.gitignore)).
- Always front the gateway with HTTPS when exposing `/panel` or API routes beyond loopback, and set a strong `ACP_API_KEY` plus a separate `ACP_PANEL_PASSWORD`.

## License

[MIT](./LICENSE)

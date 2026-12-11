# Changelog

All notable changes to **Antigravity ACP Gateway** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-11

### Added
- **Hot-Switchable Session Caching Profiles (`agw_acp/session_policy.py`)**: Added `SessionPolicyStore` (`data/session_settings.json`, atomic `0o600` writes) with three one-click profiles — `standard` (original lightweight `memory` mode), `hybrid` (default: warm RAM reuse demoting seamlessly to disk `session/resume` + `prefer` stickiness), and `pinned` (resident single-session mode with `idle_session_ttl=0` and `tool_wait_timeout=0`, bounded by `ACP_MAX_IDLE_SESSIONS` and Linux `/proc/meminfo` low-memory soft demotion).
- **Multi-Turn Account Stickiness (`ACP_ACCOUNT_STICKY_MODE`)**: Added `prefer` / `strict` / `off` routing backed by tenant-scoped conversation root keys (`X-ACP-Session-Key`, OpenAI `prompt_cache_key`, Anthropic `metadata.user_id`, or first user turn for multi-turn requests), separating active busy counts from warm `IDLE` counts during load balancing.
- **Compaction-Safe Session Retirement (`ACP_RETIRE_ON_COMPACTION`)**: Detects sharp history shrinkage on matching conversations (while shielding resident tool sessions from single-turn non-tool helper requests), retires obsolete bloated `IDLE`/`resumable` slots, and opens a clean session on the same sticky account with zero duplicate billing.
- **Zero-Plaintext Index Persistence (`ACP_PERSIST_SESSION_INDEX`)**: Atomically persists SHA-256 resumable session refs and account stickiness mappings (no prompt or message text) to `data/session_index.json` across restarts.
- **Web Console & Panel API Controls**: Added `GET/PUT /panel/session-settings`, `POST /panel/session-settings/reset`, and `POST /panel/sessions/flush-idle`, plus a strict-CSP-compliant **Session Caching & Pinning** card with live hit/miss/compaction counters in `/panel`.

### Fixed
- **Prefix Hash Stability**: Preserved pre-pruning image digests (`CanonicalMessage.image_digests`) so the `history_keep_images` sliding window no longer triggers guaranteed cache misses once old images are omitted; normalized trailing assistant whitespace during prefix hashing.
- **In-Place Thinking Tier Switching & Resume Re-Sync**: Added `ACP_ALLOW_THOUGHT_INPLACE_SWITCH` to invoke `set_config_option` in place on warm sessions instead of rebuilding cold sessions, and synchronized `model` / `thought_level` after `session/resume`.

## [0.2.0] - 2026-12-08

### Added
- **Multi-Protocol API Gateway**: Native OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/models`), and Gemini (`/v1beta/models/*`) endpoints backed by the unmodified official Google Antigravity CLI (`agy acp`).
- **Clean-Room Subprocess Isolation**: Per-account isolated `HOME` / `XDG_*` / `--gemini-dir`, `minimal-gateway` custom agent (`tools: []`), inherited secret/provider env stripping, `--disable-telemetry`, `--include-default-customizations=false`, and standard ACP `systemPrompt` capability negotiation.
- **Session Reuse & Virtual MCP Tool Loop**: Warm in-memory session reuse (`ACP_SESSION_REUSE=memory`, default `180s` idle TTL), disk `resume`, and stateless `off` modes; loopback `127.0.0.1` Virtual MCP Server with `SUSPENDED_TOOL` suspension for multi-round external tool calls.
- **Multi-Account Pool & Resilience**: Round-robin / least-load scheduling, per-account outbound proxy with forced loopback `NO_PROXY`, dual-channel ToS-disabled auto-disablement and failover, consecutive HTTP 429 fast-fail, and pre-header status code relay.
- **Web Control Panel (`/panel`)**: Zero-build light/dark UI with browser & headless OAuth callback relay, connectivity and per-account message tests, official dual-window quota monitoring, usage & cost analytics, multi-token API key management, live logs, and hot-reloaded coding-CLI prompt hygiene.
- **Docker & Release Automation**: Cache-safe `AGY_VERSION` (default `1.5.26`) and optional `AGY_EXPECTED_SHA512` Docker build args, bilingual README with light/dark SVG diagrams, `scripts/bump_version.py` SemVer helper, and GitHub Actions CI + automated Release / multi-arch GHCR workflows.

[Unreleased]: https://github.com/smxw1/antigravity-acp-gateway/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/smxw1/antigravity-acp-gateway/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/smxw1/antigravity-acp-gateway/releases/tag/v0.2.0

# Changelog

All notable changes to **Antigravity ACP Gateway** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-11

### Added
- **Native OpenAI Responses API (`POST /v1/responses`)**: Registered `/v1/responses` (plus compatibility aliases) with `parse_openai_responses_request`, `build_openai_response_object`, and stateful `OpenAIResponsesSSEEncoder` emitting monotonic `sequence_number` SSE frames (`response.created`, `response.in_progress`, reasoning summary deltas, `output_text` deltas, `function_call` item/argument streaming, `response.completed` / `response.incomplete` / `response.failed`). Supports stateless full `input` lists (matching Codex CLI `wire_api = "responses"`), `instructions`, `tools` + `function_call_output` loops, `reasoning.effort`, `text.format` (`json_object` / `json_schema`), and `prompt_cache_key` session stickiness; `previous_response_id` and `conversation` return explicit HTTP `400`.
- **Optional Strict `AGY_VERSION` Build Check (`scripts/install_agy.py`, `Dockerfile`)**: Forwarded `AGY_VERSION` and `AGY_STRICT_VERSION` into `install_agy.py` so manifest version drift always emits a warning (or fails closed when `AGY_STRICT_VERSION=true`).

### Fixed
- **Account Lifecycle, Epochs & Registry Persistence (`agw_acp/account_manager.py`, `agw_acp/panel_routes.py`, `agw_acp/login_flow.py`)**:
  - Unified `batch_toggle_accounts` with `set_enabled` so batch re-enabling resets `status="error"` back to `"ready"`, clears `last_error` and transient cooldowns, and bumps `_state_epochs`; also bump `_state_epochs` in `disable_account_for_upstream_ban`, `delete_account`, and `batch_delete_accounts`.
  - Fenced `probe_account` and `test_account_message` writebacks against `_state_epochs` and executed `disable_account_for_upstream_ban` before formatting responses so `account_disabled` reflects the actual outcome.
  - Added `OSError` rollback (restoring account records, cooldowns, and active pools or closing displaced orphan pools), deferred directory detachment until after durable `accounts.json` writes, checked raw slot symlinks before `.resolve()` so sibling slots are never deleted, and caught `OSError` as HTTP `503` JSON across all account mutation panel routes.
  - Fenced `LoginFlowManager` completions by `expected_flow_id`, extended `flow.expires_at` dynamically upon entering `exchanging`, and restored `flow.agy_redirect_uri` port/path for browser callback stdin submission.
  - Fixed `gemini` quota family suppression in both backend `quota_health_distribution` and frontend `buildQuotaSection` so Pro-only summaries no longer hide Flash groups.
- **Session Lifecycle, Failover & Accounting (`agw_acp/session_manager.py`, `agw_acp/app.py`)**:
  - Moved `_record_sticky_binding` before committing `SUSPENDED_TOOL` / `suspended_for_tool = True` (zero `await` gap before `yield TurnEvent(kind="tool_calls")`) and added shielded `cancel_session_by_id` cleanup in non-streaming `_collect_*_response` handlers.
  - Checked `not turn.prompt_task.done()` before Step 1/2 draining, tool debounce completion, and `SUSPENDED_TOOL` commit so stale tool calls on finished turns fail fast without preempting Step 3 error inspection.
  - Updated `_run_reaper_tick` and `_suspended_watchdog` to honor hot-switched `tool_wait_timeout`, retire unreachable `IDLE` sessions when `session_reuse="off"`, reap partially-cancelled parallel tool batches (`any(p.future.done())`), and pass `expected_state_seq` to prevent watchdog ABA races.
  - Removed stale `data/session_index.json` during flush/shutdown when `persist_session_index=False`.
  - Passed `exclude_account_ids` into `ready_account_count` and `allow_excluded_fallback=False` on failover retries, counted 429 retries across create and turn phases against `non_ban_failovers`, passed `expected_identity` alongside `expected_epoch` on upstream ban calls, and allowed one same-account cold rebuild when a reused session dies pre-output with a transient non-400/429/ban error.
  - Recorded completed upstream usage under a shielded scope prior to post-turn awaits, recovered partial usage on mid-stream `CancelledError` without bumping account errors or clearing cooldowns, prevented high-frequency `usage_update` frames from starving 429/ban transcript watch polling, allowed transcript byte offsets to rewind after truncation, switched `_conversation_anchor` to `hash_text`/`image_digests`, fixed multi-message trailing `tool_results` anchoring, and counted disk-resume in-place `thought_level` switches.
- **Subprocess, Stats, Storage, Security & Translators**:
  - Shielded `AcpProcess.close()` and added best-effort `proc.kill()` in `finally` to prevent orphaned `agy` workers on cancellation; stripped inherited proxy vars when `proxy_url` is blank to match `quota_client.py` (`trust_env=False`); wrapped Windows `.cmd`/`.bat` shims via `cmd.exe /d /s /c`.
  - Added trailing debounced background saves (re-checking `_dirty` after each write) in `StatsCollector`.
  - Grouped `conversations/` files by session ID together with `brain/<session_id>` mtimes in `run_storage_cleanup` to avoid deleting SQLite `.db` files while `.db-wal` is active; opened logs with `O_NOFOLLOW` (when supported) and bounded tail reads in `_truncate_log_keep_tail`.
  - Enforced fail-closed `ApiTokenStore.authenticate` on non-loopback instances when no master `ACP_API_KEY` is configured (eliminating fail-open after deleting the last sub-token), widened `/healthz` auth gating and fixed static `cfg.session_reuse` reporting in startup log and `/healthz`, prefixed panel session tokens (`agwsess_`) so expired tokens do not trigger direct-password IP lockouts, rejected boolean `timeout` in test-message panel API, handled `ClientDisconnect` in `_read_panel_json`, and forwarded `panel_password`/`allow_anonymous` in `create_panel_router`'s fallback token store.
  - Filtered JSON Schema `required` keys against retained `properties` after budget truncation, added `force_root_object=False` for OpenAI/Gemini structured output schemas, preserved top-level `arguments` on flat historical `tool_calls`, switched missing tool call IDs to deterministic per-message fallbacks, aligned legacy `role="function"` `call_id` to `call_<name>`, and fixed `_LinearGlobMatcher` end slicing for length-expanding Unicode lowercase mappings (e.g. `\u0130`).
- **Web Console, Scripts & Release Workflow**:
  - Reset session policy/login/model UI flags in `showLoginView`, rendered `异常` badge for `enabled && raw_status === "error"`, added monotonic request sequencing to `loadAccounts` and stale-`seq` guards to `loadOverview`/`loadLogs` error handlers, synced `state.defaultModel` from `/panel/overview` and `state.cachedModels` from `/panel/models?refresh=true`, handled non-OK `/auth/session` responses, hid `#logoutBtn` in loopback no-auth mode, fixed `.token-create-row` from 4 columns to 3 columns, and bumped static assets to `?v=acp16-20261211`.
  - Fixed `scripts/bump_version.py --agy <ver>` standalone updates and honored `inputs.dry_run` in `.github/workflows/release.yml` `docker` and `release` job conditions.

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

[Unreleased]: https://github.com/smxw1/antigravity-acp-gateway/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/smxw1/antigravity-acp-gateway/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/smxw1/antigravity-acp-gateway/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/smxw1/antigravity-acp-gateway/releases/tag/v0.2.0

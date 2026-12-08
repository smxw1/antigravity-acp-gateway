# Changelog

All notable changes to **Antigravity ACP Gateway** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-08

### Added
- **Multi-Protocol API Gateway**: Native OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/models`), and Gemini (`/v1beta/models/*`) endpoints backed by the unmodified official Google Antigravity CLI (`agy acp`).
- **Clean-Room Subprocess Isolation**: Per-account isolated `HOME` / `XDG_*` / `--gemini-dir`, `minimal-gateway` custom agent (`tools: []`), inherited secret/provider env stripping, `--disable-telemetry`, `--include-default-customizations=false`, and standard ACP `systemPrompt` capability negotiation.
- **Session Reuse & Virtual MCP Tool Loop**: Warm in-memory session reuse (`ACP_SESSION_REUSE=memory`, default `180s` idle TTL), disk `resume`, and stateless `off` modes; loopback `127.0.0.1` Virtual MCP Server with `SUSPENDED_TOOL` suspension for multi-round external tool calls.
- **Multi-Account Pool & Resilience**: Round-robin / least-load scheduling, per-account outbound proxy with forced loopback `NO_PROXY`, dual-channel ToS-disabled auto-disablement and failover, consecutive HTTP 429 fast-fail, and pre-header status code relay.
- **Web Control Panel (`/panel`)**: Zero-build light/dark UI with browser & headless OAuth callback relay, connectivity and per-account message tests, official dual-window quota monitoring, usage & cost analytics, multi-token API key management, live logs, and hot-reloaded coding-CLI prompt hygiene.
- **Docker & Release Automation**: Cache-safe `AGY_VERSION` (default `1.5.26`) and optional `AGY_EXPECTED_SHA512` Docker build args, bilingual README with light/dark SVG diagrams, `scripts/bump_version.py` SemVer helper, and GitHub Actions CI + automated Release / multi-arch GHCR workflows.

[Unreleased]: https://github.com/smxw1/antigravity-acp-gateway/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/smxw1/antigravity-acp-gateway/releases/tag/v0.2.0

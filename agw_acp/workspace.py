"""Isolated clean-room workspace and minimal custom agent bootstrap for agy acp."""

from __future__ import annotations

import os
import pathlib
import re

from .config import GatewayConfig

_SAFE_AGENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def render_minimal_agent_markdown(agent_name: str) -> str:
    """Return the custom agent Markdown with tools: [] to strip built-in tools cleanly."""
    if not _SAFE_AGENT_NAME_RE.match(agent_name):
        raise ValueError(f"Invalid ACP agent name: {agent_name!r}")
    return (
        "---\n"
        f"name: {agent_name}\n"
        "description: Minimal API gateway agent with all built-in tools stripped.\n"
        "tools: []\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "commandExecutionPolicy: off\n"
        "skills: []\n"
        "plugins: []\n"
        "mcpServers: []\n"
        "---\n\n"
        "You are a helpful, accurate assistant. Follow the user's instructions directly.\n"
        "Only invoke external tools when actually needed; if the prompt states a tool does not need to be called or was already called, do not invoke it.\n"
    )


def prepare_clean_environment(config: GatewayConfig) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Ensure isolated workspace, clean --gemini-dir, logs dir, and minimal agent file exist."""
    ws = config.resolved_workspace_dir
    gemini_dir = config.resolved_gemini_dir
    logs_dir = config.resolved_logs_dir

    ws.mkdir(parents=True, exist_ok=True)
    gemini_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        for secret_dir in (gemini_dir,):
            try:
                os.chmod(secret_dir, 0o700)
            except OSError:
                pass
    if config.app_data_dir is not None:
        config.app_data_dir.mkdir(parents=True, exist_ok=True)
    if config.isolated_home:
        home_dir = config.resolved_home_dir
        home_dir.mkdir(parents=True, exist_ok=True)
        (home_dir / ".config").mkdir(parents=True, exist_ok=True)
        (home_dir / ".local" / "share").mkdir(parents=True, exist_ok=True)
        (home_dir / ".local" / "state").mkdir(parents=True, exist_ok=True)
        (home_dir / ".cache").mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(home_dir, 0o700)
            except OSError:
                pass

    agents_dir = ws / ".agents" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    agent_file = agents_dir / f"{config.agent_name}.md"
    desired = render_minimal_agent_markdown(config.agent_name)
    if not agent_file.exists() or agent_file.read_text(encoding="utf-8") != desired:
        agent_file.write_text(desired, encoding="utf-8")

    return ws, gemini_dir, logs_dir

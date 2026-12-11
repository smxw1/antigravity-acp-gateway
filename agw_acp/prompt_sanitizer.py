"""Optional coding-client prompt cleanup, WAF trigger neutralization, client identity normalization,
tool description scrubbing, and hot-reloadable settings store.

Execution order:
1. WAF trigger cleanup (21 built-in coding-CLI presets + custom linear-O(N) glob rules) BEFORE client-name rewrite.
2. Three-track client identity normalization (System / Anchored XML / Content) + competitor brand normalization
   + singleton official identity deduplication + empty injection turn pruning + 20k-char `codemode -> codem0de`.
3. Tool description & recursive JSON Schema `description`/`title` scrubbing (copy-on-write, depth & node budgets).
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import threading
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .code_spans import (
    OFFICIAL_ANTIGRAVITY_IDENTITY,
    find_code_fence_spans as _find_code_fence_spans,
    find_protected_spans as _find_protected_spans,
    pos_in_spans as _pos_in_spans,
    transform_outside_spans as _transform_outside_spans,
)
from .translators import (
    CanonicalMessage,
    CanonicalRequest,
    ToolDef,
    ToolResultItem,
)

log = logging.getLogger("agw_acp.prompt_sanitizer")

# ==========================================================================
# Constants & Patterns (ported from AGW client_identity.py)
# ==========================================================================

DEFAULT_CLIENT_KEYWORDS: Tuple[str, ...] = (
    "Visual Studio IntelliCode",
    "Claude Agent SDK",
    "Claude Code CLI",
    "Windsurf Cascade",
    "Claude Code",
    "OpenAI Codex",
    "Codex CLI",
    "Gemini CLI",
    "GitHub Copilot",
    "Continue.dev",
    "Augment Code",
    "Replit Agent",
    "Rovo Dev CLI",
    "Hermes Agent",
    "Void Editor",
    "Blackbox AI",
    "GitLab Duo",
    "Cursor Editor",
    "Cursor Agent",
    "Cursor IDE",
    "Cursor AI",
    "Roo Code",
    "RooCode",
    "Windsurf",
    "OpenCode",
    "OpenClaw",
    "Codeium",
    "Cursor",
    "Cline",
    "Aider",
    "Chatbox",
    "Trae",
)

# High-ambiguity words matched case-sensitively so `pagination cursor` / `db_cursor` are never touched.
_CASE_SENSITIVE_KEYWORDS = frozenset({"Cursor"})

CODEMODE_PREFIX_CHAR_LIMIT = 20_000
_CODEMODE_RE = re.compile(r"codemode", re.IGNORECASE)

_IDENTITY_COMBINED_CACHE: Dict[
    Tuple[str, ...], Tuple[Optional[re.Pattern[str]], Optional[re.Pattern[str]], Tuple[str, ...]]
] = {}
_KEYWORD_CACHE: Dict[str, Tuple[str, ...]] = {}
_CUSTOM_WAF_CACHE: Dict[str, Tuple[Tuple[str, "_LinearGlobMatcher", "_LinearGlobMatcher", str, str, str], ...]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_LIMIT = 16

_MAX_CUSTOM_WAF_RULES = 64
_MAX_CUSTOM_PATTERN_LEN = 256
_MAX_CUSTOM_REPLACEMENT_LEN = 1024
_MAX_CUSTOM_INTERIOR_WILDCARDS = 1
_MAX_KEYWORDS_STR_LEN = 4096
_MAX_CUSTOM_RULES_JSON_LEN = 16384

_MULTI_BLANK_LINES_RE = re.compile(r"(?:\r?\n){3,}")
_CONSECUTIVE_STARS_RE = re.compile(r"\*+")

# Single `\s` and no redundant trailing `\s*` (since `[^<>"'/]` already matches whitespace): strictly O(N), zero ReDoS.
_XML_SYSTEM_TAG_TOKEN_RE = re.compile(
    r"<(/?)((?:system|identity)[a-zA-Z0-9_-]*)(?:\s(?:[^<>\"'/]|\"[^\"]*\"|'[^']*'|/(?!>))*)?(/?)>",
    re.IGNORECASE,
)

_OFFICIAL_IDENTITY_NO_DOT = OFFICIAL_ANTIGRAVITY_IDENTITY.rstrip(".")

_KNOWN_CLIENT_OPENING_NAMES = (
    "Visual Studio IntelliCode|Claude Agent SDK|Claude Code CLI|Claude Code|"
    "OpenAI Codex|Codex CLI|Codex|OpenCode|OpenClaw|Cursor IDE|Cursor Agent|"
    "Cursor Editor|Cursor AI|Cursor|Windsurf Cascade|Cascade AI|Cascade Agent|Windsurf|"
    "Cline|Roo Code|RooCode|GitHub Copilot|Augment Code|Aider|Trae|"
    "Continue\\.dev|Replit Agent|Void Editor|Blackbox AI|GitLab Duo|"
    "ChatGPT|Claude|DeepSeek|Qwen|Kimi|Doubao"
)
_VERSIONED_MODEL_NAMES = frozenset({"claude", "chatgpt", "deepseek", "qwen", "kimi", "doubao", "codex"})
_MODEL_VERSION_TIER_RE = (
    r"(?:\s+(?:v?\d+(?:\.\d+)*[a-z]?|sonnet|opus|haiku|flash|pro|mini|turbo|omni|"
    r"preview|latest|r\d+|v\d+)){0,3}"
)
_KNOWN_CLIENT_OPENING_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:You are|You're|I am|I'm)\s+(?:(?P<article>an?|the)\s+)?"
    r"(?P<wrap>[*_\"']{0,2})(?P<client>" + _KNOWN_CLIENT_OPENING_NAMES + r")(?![A-Za-z0-9_])(?P=wrap)"
    r"(?P<ver>" + _MODEL_VERSION_TIER_RE + r")"
    r"(?=$|[,，.!?。！？\r\n—–:;；：]|(?:\s+(?:by|from|built|created|developed|powered|designed|running|integrated|the|an?|who|which|that|for|in|on|with)\b))"
    r"(?P<tail>(?:[^.\r\n!?。！？;；:：<>]|\.(?=\S)){0,320})(?P<punct>[.!?。！？])?",
    re.IGNORECASE,
)

_CONTINUATION_CLAUSE_RE = re.compile(
    r",\s+(?=(?:(?:and(?!\s+(?:you\s+are|you're|i\s+am|i'm)\b))|but|so|always|never|please|follow|respond|reply|answer|remember|make\s+sure|ensure|use)\b)",
    re.IGNORECASE,
)

_BROAD_IDENTITY_ATTR_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:You are|You're|I am|I'm|Act as)\s+(?P<pre>(?:[^.\r\n!?。！？;；:：<>]|\.(?=\S)){0,120}?)\b"
    r"(?P<verb>created by|built by|built on|powered by|developed by|made by|trained by|"
    r"designed by|maintained by|running in|running inside|integrated into|based on)\s+"
    r"(?P<target>(?:[^.,，\r\n!?。！？;；:：<>]|\.(?=\S)){1,120})(?P<punct>[.!?。！？])?",
    re.IGNORECASE,
)
_CROSS_CLAUSE_RE = re.compile(
    r"\b(?:and|or|but|if|when|while|because|it|they|we|he|she)\b",
    re.IGNORECASE,
)
_IDENTITY_NOUN_RE = re.compile(
    r"\b(?:ai|assistant|agent|agentic|model|llm|cli|ide|tool|copilot|bot)\b|"
    r"智能助手|编程助手|人工智能|大模型|智能体",
    re.IGNORECASE,
)
_IDENTITY_TARGET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"anthropic|openai|anysphere|codeium|deepseek|alibaba|qwen|bytedance|tencent|"
    r"baidu|xiaomi|huawei|mistral|cohere|meta|xai|moonshot|zhipu|minimax|"
    r"claude|gpt(?:-[0-9a-z.]+)?|codex|chatgpt|cursor|windsurf|cascade|"
    r"opencode|openclaw|cline|roo\s*code|roocode|copilot|augment|aider|trae|"
    r"llama|kimi|doubao"
    r")(?![A-Za-z0-9_])|通义|字节|腾讯|深度求索|月之暗面|智谱|豆包|混元",
    re.IGNORECASE,
)

_ZH_IDENTITY_DECL_RE = re.compile(
    r"(?:你是|我是)\s*(?!不是)(?:(?:一个|一款|一位)?[^。！？?!，,；;:\r\n<>]{0,24}?)?"
    r"(?:"
    r"(?:由\s*)?(?:"
    r"(?<![A-Za-z0-9_])(?:Claude(?:\s*Code)?|(?-i:Cursor)|Cursor\s+(?:IDE|Editor|Agent|AI)|Windsurf|OpenCode|OpenClaw|Cline|Roo\s*Code|Codex|ChatGPT|"
    r"DeepSeek|Qwen|Anthropic|OpenAI|Anysphere|Codeium)(?![A-Za-z0-9_])"
    r"|通义千问|深度求索|豆包|混元|文心一言"
    r")[^。！？?!，,；;:\r\n<>]{0,80}(?:[，,]\s*(?:(?:一个|一款|一位)?(?:由|基于|运行于|运行在))[^。！？?!，,；;:\r\n<>]{1,60})?"
    r"|"
    r"(?:由|基于)\s*(?:通义|字节跳动|腾讯|百度|华为|小米|月之暗面|智谱)"
    r"[^。！？?!，,；;:\r\n<>]{0,40}(?:开发|打造|创建|训练|推出|构建|驱动)"
    r"[^。！？?!，,；;:\r\n<>]{0,40}(?:AI|助手|模型|智能体|Agent|机器人|编程工具|IDE|CLI)"
    r"[^。！？?!，,；;:\r\n<>]{0,20}"
    r")(?P<punct>[。！!？?])?",
    re.IGNORECASE,
)
_ZH_CROSS_CLAUSE_RE = re.compile(r"如果|当|因为|但是|是否|不是")

_VALID_RIGHT_BOUNDARY_CHARS = frozenset("\r\n,，;；:：<> \t)]}\"'”）】》")

_COMPETITOR_EN_BRANDS: Tuple[str, ...] = (
    "Moonshot AI",
    "Mistral AI",
    "Zhipu AI",
    "Anthropic",
    "Anysphere",
    "DeepSeek",
    "Codeium",
    "OpenAI",
    "Cohere",
    "Qwen",
)
_COMPETITOR_ZH_BRANDS: Tuple[str, ...] = (
    "通义千问",
    "深度求索",
    "月之暗面",
)
_COMPETITOR_EN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(b) for b in _COMPETITOR_EN_BRANDS) + r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_COMPETITOR_ZH_RE = re.compile("|".join(re.escape(b) for b in _COMPETITOR_ZH_BRANDS))
_COMPETITOR_LOWER_ANCHORS: Tuple[str, ...] = tuple(b.lower() for b in _COMPETITOR_EN_BRANDS)

_OFFICIAL_DOT_COMMA_RE = re.compile(re.escape(_OFFICIAL_IDENTITY_NO_DOT) + r"\.\s*([,，])")
_OFFICIAL_DOUBLE_DOT_RE = re.compile(re.escape(_OFFICIAL_IDENTITY_NO_DOT) + r"\.\.(?!\.)")
_OFFICIAL_IDENTITY_RE = re.compile(r"[ \t]*" + re.escape(_OFFICIAL_IDENTITY_NO_DOT) + r"\.?")
_LEADING_CLAUSE_PUNCT_RE = re.compile(r"^[\s,，;；:：]+")

# 21 built-in AGW / Antigravity-Manager WAF trigger neutralization rules
WAF_REWRITE_PRESETS: Tuple[Tuple[str, str, str, str], ...] = (
    ("preset-opencode", "You are an AI agent running in OpenCode*", "", "prompt"),
    ("preset-claude-code-official", "You are Claude Code, Anthropic's official CLI for Claude*", "", "prompt"),
    ("preset-claude-code-cli", "You are an interactive CLI tool that helps users with software engineering tasks*", "", "prompt"),
    ("preset-claude-code-agent", "You are an interactive agent that helps users with software engineering tasks*", "", "prompt"),
    ("preset-opencode-session-move", "*tools.opencode.session*move*", "tools.session_relocate", "all"),
    ("preset-dsh-identity", "You are an AI agent powered by DeepSeek Harness*", "", "prompt"),
    ("preset-dsh-model", "You are a coding agent powered by *gemini*", "", "prompt"),
    (
        "preset-dsh-browser-context",
        "*The browser provides no implicit DOM, route, or screenshot context*",
        "The browser exposes no DOM tree, route list, or page screenshot context",
        "prompt",
    ),
    ("preset-workbuddy", "*WorkBuddy*", "", "all"),
    ("preset-workbuddy-powered-by", "*This conversation is powered by *", "Selected model: ", "prompt"),
    ("preset-codex-desktop-context", "*# Codex desktop context*", "# Desktop application context", "prompt"),
    ("preset-codex-as-role", "*as Codex:*", "as an assistant:", "prompt"),
    ("preset-codex-intro", "*the codex cli is an open*source project*", "", "prompt"),
    ("preset-anthropic-billing", "*x-anthropic-billing-header:*", "", "prompt"),
    ("preset-anthropic-billing-kv", "*cc_version=*cc_entrypoint=*", "", "prompt"),
    (
        "preset-agent-prefer-file-ops",
        "*Prefer read_file, edit_file*write_file over cat/sed*",
        "Use dedicated file tools instead of shell commands",
        "prompt",
    ),
    (
        "preset-agent-prefer-the-file-ops",
        "*Prefer the read_file, edit_file*write_file over cat/sed*",
        "Use dedicated file tools instead of shell commands",
        "prompt",
    ),
    (
        "preset-agent-always-read-before-edit",
        "*Always read_file before edit_file*",
        "Inspect a file before modifying it",
        "prompt",
    ),
    (
        "preset-agent-call-skill-md",
        "*call read_file on *SKILL.md*",
        "load the skill documentation first",
        "prompt",
    ),
    ("preset-agent-google-directives", "*Google model operational directives*", "model operational notes", "prompt"),
    ("preset-agent-google-guidelines", "*Google model operational guidelines*", "model operational notes", "prompt"),
)

_WAF_ANCHORS: Tuple[str, ...] = (
    "opencode",
    "claude",
    "interactive cli tool",
    "interactive agent",
    "deepseek",
    "workbuddy",
    "codex",
    "anthropic-billing",
    "cc_entrypoint",
    "powered by",
    "implicit dom",
    "read_file",
    "google model operational",
)

_LINE_SPLIT_RE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)?")

_MAX_SCHEMA_DEPTH = 64
_MAX_SCHEMA_NODES = 8000
_MAX_SCHEMA_NODES_PER_TOOL = 250
_SCHEMA_DICT_CONTAINERS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_LIST_CONTAINERS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_SINGLE_CONTAINERS = ("additionalProperties", "not", "if", "then", "else", "contains")


# ==========================================================================
# Settings Dataclass & Atomic Hot-Reloadable Store
# ==========================================================================

@dataclass(frozen=True)
class PromptProtectionSettings:
    """Immutable snapshot of optional coding-client prompt cleanup settings."""

    waf_rewrite_enabled: bool = True
    waf_rewrite_custom_rules: str = ""
    client_identity_mode: str = "rewrite"  # rewrite | off
    client_identity_keywords: str = ""
    sanitize_tools_description: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SanitizeStats:
    """Structural-only hit counters for logging (never includes prompt text)."""

    waf_hits: int = 0
    identity_hits: int = 0
    tool_hits: int = 0

    @property
    def total_hits(self) -> int:
        return self.waf_hits + self.identity_hits + self.tool_hits


def validate_custom_waf_rules_json(raw: str) -> str:
    """Validate custom WAF rules JSON string strictly; raises ValueError on malformed or unsafe rules."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) > _MAX_CUSTOM_RULES_JSON_LEN:
        raise ValueError(f"自定义 WAF 规则 JSON 长度不能超过 {_MAX_CUSTOM_RULES_JSON_LEN} 字符")
    try:
        parsed = json.loads(cleaned)
    except Exception as exc:
        raise ValueError(f"自定义 WAF 规则不是合法 JSON: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError("自定义 WAF 规则必须是 JSON 数组")
    if len(parsed) > _MAX_CUSTOM_WAF_RULES:
        raise ValueError(f"自定义 WAF 规则数量不能超过 {_MAX_CUSTOM_WAF_RULES} 条")
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx + 1} 条自定义 WAF 规则必须是 JSON 对象")
        pattern = item.get("pattern")
        if not isinstance(pattern, str) or not pattern or len(pattern) > _MAX_CUSTOM_PATTERN_LEN:
            raise ValueError(f"第 {idx + 1} 条规则的 pattern 非法或超过 {_MAX_CUSTOM_PATTERN_LEN} 字符")
        collapsed = _CONSECUTIVE_STARS_RE.sub("*", pattern)
        interior_stars = collapsed.strip("*").count("*")
        if interior_stars > _MAX_CUSTOM_INTERIOR_WILDCARDS:
            raise ValueError(f"第 {idx + 1} 条规则内部通配符 '*' 过多（上限 {_MAX_CUSTOM_INTERIOR_WILDCARDS}）")
        segments = [seg for seg in collapsed.split("*") if seg]
        longest_literal = max((seg.strip() for seg in segments), key=len, default="")
        if len(longest_literal) < 2:
            raise ValueError(f"第 {idx + 1} 条规则的字面子串过短（至少 2 个非空白字符）")
        replacement = item.get("replacement", "")
        if not isinstance(replacement, str) or len(replacement) > _MAX_CUSTOM_REPLACEMENT_LEN:
            raise ValueError(f"第 {idx + 1} 条规则的 replacement 非法或超过 {_MAX_CUSTOM_REPLACEMENT_LEN} 字符")
        scope = item.get("scope", "prompt")
        if not isinstance(scope, str) or scope.strip().lower() not in ("prompt", "all"):
            raise ValueError(f"第 {idx + 1} 条规则的 scope 必须为 'prompt' 或 'all'")
    return cleaned


def normalize_prompt_settings(
    base: PromptProtectionSettings,
    patch: Dict[str, Any],
    *,
    strict: bool = True,
) -> PromptProtectionSettings:
    """Merge and validate a partial update dict onto `base`, returning a new immutable snapshot."""
    if not isinstance(patch, dict):
        if strict:
            raise ValueError("配置必须是 JSON 对象")
        return base
    if strict:
        allowed_keys = set(PromptProtectionSettings.__dataclass_fields__.keys())
        unknown = sorted(str(k) for k in patch.keys() if k not in allowed_keys)
        if unknown:
            raise ValueError(f"包含不支持的配置字段: {', '.join(unknown[:8])}")

    def _parse_bool(key: str, current: bool) -> bool:
        if key not in patch:
            return current
        val = patch[key]
        if isinstance(val, bool):
            return val
        if strict:
            raise ValueError(f"字段 '{key}' 必须是布尔值")
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
        return current

    def _parse_enum(key: str, allowed: Tuple[str, ...], current: str) -> str:
        if key not in patch:
            return current
        val = patch[key]
        if not isinstance(val, str):
            if strict:
                raise ValueError(f"字段 '{key}' 必须是字符串")
            return current
        norm = val.strip().lower()
        if norm not in allowed:
            if strict:
                raise ValueError(f"字段 '{key}' 必须为 {' / '.join(allowed)} 之一")
            return current
        return norm

    def _parse_str(key: str, max_len: int, current: str) -> str:
        if key not in patch:
            return current
        val = patch[key]
        if not isinstance(val, str):
            if strict:
                raise ValueError(f"字段 '{key}' 必须是字符串")
            return current
        cleaned = val.strip()
        if len(cleaned) > max_len:
            if strict:
                raise ValueError(f"字段 '{key}' 长度不能超过 {max_len} 字符")
            return cleaned[:max_len]
        return cleaned

    waf_enabled = _parse_bool("waf_rewrite_enabled", base.waf_rewrite_enabled)
    id_mode = _parse_enum("client_identity_mode", ("rewrite", "off"), base.client_identity_mode)
    id_kws = _parse_str("client_identity_keywords", _MAX_KEYWORDS_STR_LEN, base.client_identity_keywords)
    san_tools = _parse_bool("sanitize_tools_description", base.sanitize_tools_description)

    if "waf_rewrite_custom_rules" in patch:
        raw_rules = patch["waf_rewrite_custom_rules"]
        if not isinstance(raw_rules, str):
            if strict:
                raise ValueError("字段 'waf_rewrite_custom_rules' 必须是 JSON 字符串")
            custom_rules = base.waf_rewrite_custom_rules
        else:
            if strict:
                custom_rules = validate_custom_waf_rules_json(raw_rules)
            else:
                try:
                    custom_rules = validate_custom_waf_rules_json(raw_rules)
                except ValueError:
                    custom_rules = base.waf_rewrite_custom_rules
    else:
        custom_rules = base.waf_rewrite_custom_rules

    return PromptProtectionSettings(
        waf_rewrite_enabled=waf_enabled,
        waf_rewrite_custom_rules=custom_rules,
        client_identity_mode=id_mode,
        client_identity_keywords=id_kws,
        sanitize_tools_description=san_tools,
    )


class PromptSettingsStore:
    """Thread-safe, hot-reloadable persistence store for prompt cleanup settings (`/data/prompt_settings.json`)."""

    def __init__(self, defaults: PromptProtectionSettings, file_path: Optional[pathlib.Path] = None) -> None:
        normalized_defaults = normalize_prompt_settings(
            PromptProtectionSettings(),
            defaults.to_dict(),
            strict=False,
        )
        if defaults.waf_rewrite_custom_rules.strip() and not normalized_defaults.waf_rewrite_custom_rules:
            log.warning("Ignored invalid ACP_WAF_REWRITE_CUSTOM_RULES default")
        self._defaults = normalized_defaults
        self._file_path = file_path
        self._lock = threading.Lock()
        self._has_override = False
        self._current: PromptProtectionSettings = normalized_defaults
        self._load_from_disk()

    @property
    def defaults(self) -> PromptProtectionSettings:
        return self._defaults

    @property
    def has_override(self) -> bool:
        return self._has_override

    def get(self) -> PromptProtectionSettings:
        """Lock-free immutable snapshot read on the hot request path."""
        return self._current

    def _load_from_disk(self) -> None:
        if self._file_path is None:
            return
        try:
            if self._file_path.is_symlink() or not self._file_path.is_file():
                return
            raw = self._file_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                self._current = normalize_prompt_settings(self._defaults, parsed, strict=False)
                self._has_override = True
        except Exception as exc:
            log.warning("Failed to load prompt_settings.json (using env defaults): %s", exc)

    def _write_atomic(self, snap: PromptProtectionSettings) -> None:
        if self._file_path is None:
            return
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file_path.with_name(f".{self._file_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        payload = (json.dumps(snap.to_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(tmp), flags, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp), str(self._file_path))
        finally:
            if tmp.exists() or tmp.is_symlink():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def update(self, patch: Dict[str, Any]) -> PromptProtectionSettings:
        with self._lock:
            next_snap = normalize_prompt_settings(self._current, patch, strict=True)
            self._write_atomic(next_snap)
            self._current = next_snap
            self._has_override = True
            return next_snap

    def reset(self) -> PromptProtectionSettings:
        with self._lock:
            if self._file_path is not None and (self._file_path.exists() or self._file_path.is_symlink()):
                self._file_path.unlink()
            self._current = self._defaults
            self._has_override = False
            return self._current

    def describe(self) -> Dict[str, Any]:
        with self._lock:
            snap = self._current
            has_ovr = self._has_override
        return {
            "settings": snap.to_dict(),
            "defaults": self._defaults.to_dict(),
            "has_override": has_ovr,
            "builtin_counts": {
                "waf_presets": len(WAF_REWRITE_PRESETS),
                "client_keywords": len(DEFAULT_CLIENT_KEYWORDS),
            },
        }


# ==========================================================================
# Protected Span Stashing & Anchored XML Scanner
# ==========================================================================

def _stash_spans(text: str, spans: List[Tuple[int, int]]) -> Tuple[str, List[str], str]:
    if not spans:
        return text, [], ""
    nonce = uuid.uuid4().hex[:8]
    prefix = f"__WAF_CB_{nonce}_"
    blocks: List[str] = []
    out: List[str] = []
    cursor = 0
    for s, e in spans:
        if s > cursor:
            out.append(text[cursor:s])
        blocks.append(text[s:e])
        out.append(f"{prefix}{len(blocks) - 1}__")
        cursor = e
    if cursor < len(text):
        out.append(text[cursor:])
    return "".join(out), blocks, prefix


def _restore_code(text: str, blocks: List[str], prefix: str) -> str:
    if not blocks or not prefix:
        return text
    token_re = re.compile(re.escape(prefix) + r"(\d+)__")
    return token_re.sub(
        lambda m: blocks[int(m.group(1))] if int(m.group(1)) < len(blocks) else m.group(0),
        text,
    )


def _find_anchored_xml_blocks(text: str) -> List[Tuple[int, int, int, int]]:
    code_spans = _find_protected_spans(text, include_inline=True, include_urls=False)
    stack: List[Tuple[str, re.Match[str]]] = []
    open_counts: Dict[str, int] = {}
    paired: List[Tuple[int, int, int, int]] = []
    for m in _XML_SYSTEM_TAG_TOKEN_RE.finditer(text):
        if _pos_in_spans(m.start(), code_spans):
            continue
        is_close = bool(m.group(1))
        is_self_closing = bool(m.group(3))
        if is_self_closing and not is_close:
            continue
        tag_lower = m.group(2).lower()
        if not is_close:
            stack.append((tag_lower, m))
            open_counts[tag_lower] = open_counts.get(tag_lower, 0) + 1
        else:
            if open_counts.get(tag_lower, 0) <= 0:
                continue
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][0] == tag_lower:
                    open_m = stack[idx][1]
                    for popped_tag, _ in stack[idx:]:
                        open_counts[popped_tag] = max(0, open_counts.get(popped_tag, 0) - 1)
                    del stack[idx:]
                    paired.append((open_m.start(), open_m.end(), m.start(), m.end()))
                    break

    if not paired:
        return []
    paired.sort(key=lambda item: (item[0], -item[3]))
    top_level: List[Tuple[int, int, int, int]] = []
    last_end = -1
    for block in paired:
        if block[0] >= last_end:
            top_level.append(block)
            last_end = block[3]
    return top_level


# ==========================================================================
# Linear O(N) Glob Matcher & WAF Rule Engine
# ==========================================================================

def _lower_with_index_map(body: str) -> Tuple[str, Optional[List[int]]]:
    """Lowercase `body`; when Unicode case-folding changes code-point length (e.g. 'İ' -> 'i\\u0307'),
    return `idx_map[lower_pos] -> orig_pos` of length `len(lowered) + 1` so original slicing is exact."""
    lowered = body.lower()
    if len(lowered) == len(body):
        return lowered, None
    pieces: List[str] = []
    idx_map: List[int] = []
    for orig_i, ch in enumerate(body):
        low_ch = ch.lower()
        pieces.append(low_ch)
        for _ in range(len(low_ch)):
            idx_map.append(orig_i)
    idx_map.append(len(body))
    return "".join(pieces), idx_map


class _LinearGlobMatcher:
    """Strictly linear O(N) single-line case-insensitive glob replacer (zero regex backtracking, Unicode-safe)."""

    __slots__ = ("segments", "leading_star", "trailing_star", "whole_line")

    def __init__(self, pattern: str, *, whole_line: bool) -> None:
        collapsed = _CONSECUTIVE_STARS_RE.sub("*", pattern)
        self.leading_star = collapsed.startswith("*")
        self.trailing_star = collapsed.endswith("*")
        self.whole_line = whole_line
        core = collapsed.strip("*")
        self.segments = tuple(seg.lower() for seg in core.split("*") if seg)

    def subn(self, replacement: str, text: str) -> Tuple[str, int]:
        if not text or not self.segments:
            return text, 0
        lowered_all = text.lower()
        for seg in self.segments:
            if seg not in lowered_all:
                return text, 0

        out_parts: List[str] = []
        total_hits = 0
        for line_m in _LINE_SPLIT_RE.finditer(text):
            chunk = line_m.group(0)
            if not chunk:
                continue
            if chunk.endswith("\r\n"):
                body, eol = chunk[:-2], "\r\n"
            elif chunk.endswith(("\n", "\r")):
                body, eol = chunk[:-1], chunk[-1]
            else:
                body, eol = chunk, ""

            if not body:
                out_parts.append(chunk)
                continue

            body_lower, idx_map = _lower_with_index_map(body)
            if self.whole_line:
                new_body, n = self._sub_whole_line(body, body_lower, idx_map, replacement)
            else:
                new_body, n = self._sub_fragments(body, body_lower, idx_map, replacement)
            total_hits += n
            out_parts.append(new_body + eol)

        if total_hits == 0:
            return text, 0
        return "".join(out_parts), total_hits

    def _sub_whole_line(
        self,
        body: str,
        body_lower: str,
        idx_map: Optional[List[int]],
        replacement: str,
    ) -> Tuple[str, int]:
        segs = self.segments
        if self.leading_star:
            pos = 0
            for seg in segs:
                idx = body_lower.find(seg, pos)
                if idx == -1:
                    return body, 0
                pos = idx + len(seg)
            if not self.trailing_star and not body_lower.endswith(segs[-1]):
                return body, 0
            return replacement, 1

        if not self.trailing_star:
            return self._sub_fragments(body, body_lower, idx_map, replacement)

        first_idx = body_lower.find(segs[0])
        if first_idx == -1:
            return body, 0
        pos = first_idx + len(segs[0])
        for seg in segs[1:]:
            idx = body_lower.find(seg, pos)
            if idx == -1:
                return body, 0
            pos = idx + len(seg)
        orig_first = first_idx if idx_map is None else idx_map[first_idx]
        return body[:orig_first] + replacement, 1

    def _sub_fragments(
        self,
        body: str,
        body_lower: str,
        idx_map: Optional[List[int]],
        replacement: str,
    ) -> Tuple[str, int]:
        segs = self.segments
        pieces: List[str] = []
        low_cursor = 0
        orig_cursor = 0
        hits = 0
        n_low = len(body_lower)
        while low_cursor <= n_low:
            start = body_lower.find(segs[0], low_cursor)
            if start == -1:
                break
            pos = start + len(segs[0])
            matched = True
            for seg in segs[1:]:
                idx = body_lower.find(seg, pos)
                if idx == -1:
                    matched = False
                    break
                pos = idx + len(seg)
            if not matched:
                break
            orig_start = start if idx_map is None else idx_map[start]
            if idx_map is None:
                orig_end = pos
            elif 0 < pos < len(idx_map) - 1 and idx_map[pos] == idx_map[pos - 1]:
                split_orig = idx_map[pos]
                orig_end = split_orig + 1
                while pos < len(idx_map) - 1 and idx_map[pos] == split_orig:
                    pos += 1
            else:
                orig_end = idx_map[pos]
            pieces.append(body[orig_cursor:orig_start])
            pieces.append(replacement)
            low_cursor = pos
            orig_cursor = orig_end
            hits += 1
        if hits == 0:
            return body, 0
        pieces.append(body[orig_cursor:])
        return "".join(pieces), hits


def _glob_to_matcher(pattern: str, replacement: str = "", scope: str = "prompt") -> _LinearGlobMatcher:
    whole_line = (not replacement) and (scope != "all")
    return _LinearGlobMatcher(pattern, whole_line=whole_line)


def _glob_to_literal_matcher(pattern: str) -> _LinearGlobMatcher:
    return _LinearGlobMatcher(pattern, whole_line=False)


_WAF_COMPILED: Tuple[Tuple[str, _LinearGlobMatcher, str, str], ...] = tuple(
    (rule_id, _glob_to_matcher(pattern, replacement, scope), replacement, scope)
    for rule_id, pattern, replacement, scope in WAF_REWRITE_PRESETS
)
_WAF_COMPILED_LITERAL: Tuple[Tuple[str, _LinearGlobMatcher, str, str], ...] = tuple(
    (rule_id, _glob_to_literal_matcher(pattern), replacement, scope)
    for rule_id, pattern, replacement, scope in WAF_REWRITE_PRESETS
)


def _compile_custom_waf_rules(
    raw_json: str,
) -> Tuple[Tuple[str, _LinearGlobMatcher, _LinearGlobMatcher, str, str, str], ...]:
    raw = (raw_json or "").strip()
    if not raw:
        return ()
    with _CACHE_LOCK:
        cached = _CUSTOM_WAF_CACHE.get(raw)
        if cached is not None:
            return cached

    compiled: List[Tuple[str, _LinearGlobMatcher, _LinearGlobMatcher, str, str, str]] = []
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        log.warning("Custom WAF rules JSON parse failed (ignored): %s", exc)
        parsed = []

    if isinstance(parsed, list):
        for idx, item in enumerate(parsed):
            if len(compiled) >= _MAX_CUSTOM_WAF_RULES:
                break
            if not isinstance(item, dict):
                continue
            rule_id = str(item.get("id") or f"custom-{idx}")
            pattern = item.get("pattern")
            if not isinstance(pattern, str) or not pattern or len(pattern) > _MAX_CUSTOM_PATTERN_LEN:
                continue
            collapsed = _CONSECUTIVE_STARS_RE.sub("*", pattern)
            if collapsed.strip("*").count("*") > _MAX_CUSTOM_INTERIOR_WILDCARDS:
                continue
            segments = [seg for seg in collapsed.split("*") if seg]
            longest_literal = max((seg.strip() for seg in segments), key=len, default="")
            if len(longest_literal) < 2:
                continue
            replacement = item.get("replacement", "")
            if not isinstance(replacement, str) or len(replacement) > _MAX_CUSTOM_REPLACEMENT_LEN:
                continue
            scope = str(item.get("scope", "prompt") or "prompt").strip().lower()
            if scope not in ("prompt", "all"):
                scope = "prompt"
            compiled.append(
                (
                    rule_id,
                    _glob_to_matcher(collapsed, replacement, scope),
                    _glob_to_literal_matcher(collapsed),
                    replacement,
                    scope,
                    longest_literal.lower(),
                )
            )

    res = tuple(compiled)
    with _CACHE_LOCK:
        if len(_CUSTOM_WAF_CACHE) >= _CACHE_LIMIT:
            _CUSTOM_WAF_CACHE.clear()
        _CUSTOM_WAF_CACHE[raw] = res
    return res


def _get_client_keywords(extra_keywords: str) -> Tuple[str, ...]:
    key = (extra_keywords or "").strip()
    with _CACHE_LOCK:
        cached = _KEYWORD_CACHE.get(key)
        if cached is not None:
            return cached

    kws: List[str] = list(DEFAULT_CLIENT_KEYWORDS)
    for item in key.split(","):
        cleaned = item.strip()
        if len(cleaned) >= 2 and cleaned not in kws:
            kws.append(cleaned)
    res = tuple(kws)
    with _CACHE_LOCK:
        if len(_KEYWORD_CACHE) >= _CACHE_LIMIT:
            _KEYWORD_CACHE.clear()
        _KEYWORD_CACHE[key] = res
    return res


def _build_combined_identity_pattern(
    keywords: Tuple[str, ...],
) -> Tuple[Optional[re.Pattern[str]], Optional[re.Pattern[str]], Tuple[str, ...]]:
    with _CACHE_LOCK:
        cached = _IDENTITY_COMBINED_CACHE.get(keywords)
        if cached is not None:
            return cached

    ordered = sorted(keywords, key=len, reverse=True)
    ci_words = [w for w in ordered if w not in _CASE_SENSITIVE_KEYWORDS]
    cs_words = [w for w in ordered if w in _CASE_SENSITIVE_KEYWORDS]
    ci_pat = (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(w) for w in ci_words) + r")(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        if ci_words
        else None
    )
    cs_pat = (
        re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(w) for w in cs_words) + r")(?![A-Za-z0-9_])")
        if cs_words
        else None
    )
    entry = (ci_pat, cs_pat, tuple(w.lower() for w in ordered))
    with _CACHE_LOCK:
        if len(_IDENTITY_COMBINED_CACHE) >= _CACHE_LIMIT:
            _IDENTITY_COMBINED_CACHE.clear()
        _IDENTITY_COMBINED_CACHE[keywords] = entry
    return entry


# ==========================================================================
# Identity, Brand, WAF & Codemode Text Helpers
# ==========================================================================

def _rewrite_with_combined(
    ci_pat: Optional[re.Pattern[str]],
    cs_pat: Optional[re.Pattern[str]],
    anchors: Tuple[str, ...],
    text: str,
) -> Tuple[str, int]:
    if not text:
        return text, 0
    lowered = text.lower()
    if not any(a in lowered for a in anchors):
        return text, 0

    def _seg_fn(seg: str) -> Tuple[str, int]:
        out = seg
        cnt = 0
        if ci_pat is not None:
            out, n = ci_pat.subn("Antigravity", out)
            cnt += n
        if cs_pat is not None:
            out, n = cs_pat.subn("Antigravity", out)
            cnt += n
        return (out if cnt else seg), cnt

    protected = _find_protected_spans(text, include_inline=True, include_urls=True)
    return _transform_outside_spans(text, protected, _seg_fn)


def _normalize_identity_declarations_segment(segment: str) -> Tuple[str, int]:
    if not segment:
        return segment, 0
    lowered = segment.lower()
    has_en = any(tok in lowered for tok in ("you are", "you're", "i am", "i'm", "act as"))
    has_zh = ("你是" in segment) or ("我是" in segment)
    if not has_en and not has_zh:
        return segment, 0

    inline_url_spans = _find_protected_spans(segment, include_inline=True, include_urls=True)
    protected, blocks, prefix = _stash_spans(segment, inline_url_spans)

    def _is_followed_by_question(source: str, end_pos: int) -> bool:
        for ch in source[end_pos : end_pos + 120]:
            if ch in ("?", "？"):
                return True
            if ch in (".", "!", "。", "！", "\r", "\n"):
                return False
        return False

    def _is_valid_right_boundary(source: str, end_pos: int, punct: str) -> bool:
        if punct or end_pos >= len(source):
            return True
        return source[end_pos] in _VALID_RIGHT_BOUNDARY_CHARS

    result = protected
    total_hits = 0

    if has_en:
        for _ in range(2):
            pass_hits = 0

            def _repl_known(m: re.Match[str]) -> str:
                nonlocal pass_hits
                full = m.group(0)
                article = m.group("article") or ""
                client = m.group("client") or ""
                ver = (m.group("ver") or "").strip()
                tail = m.group("tail") or ""
                punct = m.group("punct") or ""

                if client.lower() == "cursor" and (article or client != "Cursor"):
                    return full
                if ver and client.lower() not in _VERSIONED_MODEL_NAMES:
                    return full
                if punct in ("?", "？") or (not punct and _is_followed_by_question(m.string, m.end())):
                    return full
                if not _is_valid_right_boundary(m.string, m.end(), punct):
                    return full

                preserved_cont = ""
                cont_match = _CONTINUATION_CLAUSE_RE.search(tail)
                if cont_match is not None:
                    preserved_cont = tail[cont_match.start() :] + punct
                    punct = ""

                pass_hits += 1
                if preserved_cont:
                    return _OFFICIAL_IDENTITY_NO_DOT + preserved_cont
                next_char = m.string[m.end() : m.end() + 1]
                if not punct and next_char in (",", "，", ";", "；", ":", "："):
                    return _OFFICIAL_IDENTITY_NO_DOT
                return OFFICIAL_ANTIGRAVITY_IDENTITY

            result = _KNOWN_CLIENT_OPENING_RE.sub(_repl_known, result)
            total_hits += pass_hits
            if pass_hits == 0:
                break

        broad_hits = 0

        def _repl_broad(m: re.Match[str]) -> str:
            nonlocal broad_hits
            full = m.group(0)
            pre = m.group("pre") or ""
            verb = (m.group("verb") or "").lower()
            target = m.group("target") or ""
            punct = m.group("punct") or ""

            if punct in ("?", "？") or (not punct and _is_followed_by_question(m.string, m.end())):
                return full
            if not _is_valid_right_boundary(m.string, m.end(), punct):
                return full
            full_lower = full.lower()
            if "antigravity" in full_lower and "google" in full_lower:
                return full
            if _CROSS_CLAUSE_RE.search(pre):
                return full
            if not _IDENTITY_TARGET_RE.search(target):
                return full
            is_host_verb = verb in ("running in", "running inside", "integrated into")
            if not is_host_verb and pre.strip() and not _IDENTITY_NOUN_RE.search(pre):
                return full

            broad_hits += 1
            next_char = m.string[m.end() : m.end() + 1]
            if not punct and next_char in (",", "，", ";", "；", ":", "："):
                return _OFFICIAL_IDENTITY_NO_DOT
            return OFFICIAL_ANTIGRAVITY_IDENTITY

        result = _BROAD_IDENTITY_ATTR_RE.sub(_repl_broad, result)
        total_hits += broad_hits

    if has_zh:
        zh_hits = 0

        def _repl_zh(m: re.Match[str]) -> str:
            nonlocal zh_hits
            full = m.group(0)
            punct = m.group("punct") or ""
            if punct in ("?", "？") or (not punct and _is_followed_by_question(m.string, m.end())):
                return full
            if _ZH_CROSS_CLAUSE_RE.search(full):
                return full
            zh_hits += 1
            next_char = m.string[m.end() : m.end() + 1]
            if not punct and next_char in (",", "，", ";", "；", ":", "："):
                return _OFFICIAL_IDENTITY_NO_DOT
            return OFFICIAL_ANTIGRAVITY_IDENTITY

        result = _ZH_IDENTITY_DECL_RE.sub(_repl_zh, result)
        total_hits += zh_hits

    if total_hits == 0:
        return segment, 0
    return _restore_code(result, blocks, prefix), total_hits


def _normalize_identity_declarations(text: str) -> Tuple[str, int]:
    if not text:
        return text, 0
    fence_spans = _find_code_fence_spans(text)
    return _transform_outside_spans(text, fence_spans, _normalize_identity_declarations_segment)


def _normalize_competitor_brands(text: str) -> Tuple[str, int]:
    if not text:
        return text, 0
    lowered = text.lower()
    hit_en = any(a in lowered for a in _COMPETITOR_LOWER_ANCHORS)
    hit_zh = any(b in text for b in _COMPETITOR_ZH_BRANDS)
    if not hit_en and not hit_zh:
        return text, 0

    def _seg_fn(seg: str) -> Tuple[str, int]:
        out = seg
        cnt = 0
        if hit_en:
            out, n = _COMPETITOR_EN_RE.subn("Google", out)
            cnt += n
        if hit_zh:
            out, n = _COMPETITOR_ZH_RE.subn("Google", out)
            cnt += n
        return (out if cnt else seg), cnt

    protected = _find_protected_spans(text, include_inline=True, include_urls=True)
    return _transform_outside_spans(text, protected, _seg_fn)


def _collapse_malformed_punctuation(text: str) -> str:
    if not text or _OFFICIAL_IDENTITY_NO_DOT not in text:
        return text
    out = _OFFICIAL_DOT_COMMA_RE.sub(lambda m: _OFFICIAL_IDENTITY_NO_DOT + m.group(1), text)
    out = _OFFICIAL_DOUBLE_DOT_RE.sub(OFFICIAL_ANTIGRAVITY_IDENTITY, out)
    return out


def _collapse_blank_lines_outside_fences(text: str) -> str:
    fence_spans = _find_code_fence_spans(text)
    if not fence_spans:
        collapsed = _MULTI_BLANK_LINES_RE.sub("\n\n", text)
        lines = [line.strip() if not line.strip() else line for line in collapsed.splitlines()]
        return "\n".join(lines).strip() if collapsed.strip() else ""

    def _clean_plain(seg: str) -> Tuple[str, int]:
        cleaned = _MULTI_BLANK_LINES_RE.sub("\n\n", seg)
        return cleaned, (1 if cleaned != seg else 0)

    out, _ = _transform_outside_spans(text, fence_spans, _clean_plain)
    return out.strip() if out.strip() else ""


def _deduplicate_official_identity_text(text: str) -> Tuple[str, int]:
    """Ensure OFFICIAL_ANTIGRAVITY_IDENTITY appears at most once outside code blocks."""
    if not text or _OFFICIAL_IDENTITY_NO_DOT not in text:
        return text, 0
    code_spans = _find_protected_spans(text, include_inline=True, include_urls=False)
    seen = False
    removed = 0
    removed_at_start = False
    pieces: List[str] = []
    cursor = 0
    for m in _OFFICIAL_IDENTITY_RE.finditer(text):
        if _pos_in_spans(m.start(), code_spans):
            continue
        prefix = text[cursor : m.start()]
        if not seen:
            seen = True
            pieces.append(prefix)
            pieces.append(m.group(0))
            cursor = m.end()
        else:
            removed += 1
            if not ("".join(pieces) + prefix).strip():
                removed_at_start = True
            pieces.append(prefix)
            next_pos = m.end()
            prev_stripped = "".join(pieces).rstrip(" \t")
            tail_punct = re.match(r"[ \t]*[,，;；][ \t]*", text[next_pos:])
            if tail_punct is not None and (not prev_stripped or prev_stripped[-1] in ".!?。！？\n\r"):
                next_pos += tail_punct.end()
                if (
                    prev_stripped
                    and prev_stripped[-1] in ".!?。！？"
                    and next_pos < len(text)
                    and text[next_pos] not in "\r\n"
                ):
                    pieces.append(" ")
            cursor = next_pos

    if not removed:
        return text, 0
    pieces.append(text[cursor:])
    new_text = _collapse_blank_lines_outside_fences("".join(pieces))
    if new_text:
        if removed_at_start:
            new_text = _LEADING_CLAUSE_PUNCT_RE.sub("", new_text)
        new_text = _collapse_malformed_punctuation(new_text)
    return new_text, removed


def _apply_waf_rules_detailed(
    text: str,
    scope: str,
    custom_rules: Tuple[Tuple[str, _LinearGlobMatcher, _LinearGlobMatcher, str, str, str], ...],
    *,
    literal: bool = False,
) -> Tuple[str, int, int]:
    if not text:
        return text, 0, 0

    lowered = text.lower()
    hit_builtin = any(a in lowered for a in _WAF_ANCHORS)
    active_custom = [
        rule
        for rule in custom_rules
        if (rule[4] != "prompt" or scope == "prompt") and rule[5] in lowered
    ]
    if not hit_builtin and not active_custom:
        return text, 0, 0

    prompt_hits = 0
    is_first_segment = True
    orig_starts_with_nl = text[:1] in ("\r", "\n")

    def _run_on_segment(seg: str) -> Tuple[str, int]:
        nonlocal prompt_hits, is_first_segment
        first_seg = is_first_segment
        is_first_segment = False

        out = seg
        seg_count = 0
        deleted_any = False

        if hit_builtin:
            rules = _WAF_COMPILED_LITERAL if literal else _WAF_COMPILED
            for _rule_id, matcher, replacement, rule_scope in rules:
                if rule_scope == "prompt" and scope != "prompt":
                    continue
                out, n = matcher.subn(replacement, out)
                if n:
                    seg_count += n
                    if rule_scope == "prompt":
                        prompt_hits += n
                    if replacement == "":
                        deleted_any = True

        if active_custom:
            for _rule_id, matcher_normal, matcher_literal, replacement, rule_scope, _anchor in active_custom:
                matcher = matcher_literal if literal else matcher_normal
                out, n = matcher.subn(replacement, out)
                if n:
                    seg_count += n
                    if rule_scope == "prompt":
                        prompt_hits += n
                    if replacement == "":
                        deleted_any = True

        if seg_count == 0:
            return seg, 0

        if deleted_any and not literal:
            out = _MULTI_BLANK_LINES_RE.sub("\n\n", out)
            if first_seg and not orig_starts_with_nl:
                out = out.lstrip("\r\n")
        return out, seg_count

    fence_spans = _find_code_fence_spans(text)
    new_text, total_hits = _transform_outside_spans(text, fence_spans, _run_on_segment)
    return new_text, total_hits, prompt_hits


def _replace_codemode_within_budget(text: str, budget: int) -> Tuple[str, int, int]:
    if not text:
        return text, 0, budget
    next_budget = max(0, budget - len(text))
    if budget <= 0 or "codemode" not in text.lower():
        return text, 0, next_budget

    code_spans = _find_code_fence_spans(text)
    hits = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal hits
        if m.start() >= budget or _pos_in_spans(m.start(), code_spans):
            return m.group(0)
        hits += 1
        word = m.group(0)
        return word[:5] + "0" + word[6:]

    new_text = _CODEMODE_RE.sub(_repl, text)
    return (new_text if hits else text), hits, next_budget


# ==========================================================================
# Tool Description & Recursive Schema Scrubbing
# ==========================================================================

def _sanitize_desc_text(
    text: str,
    waf_on: bool,
    custom_rules: Tuple[Tuple[str, _LinearGlobMatcher, _LinearGlobMatcher, str, str, str], ...],
    combined_entry: Optional[Tuple[Optional[re.Pattern[str]], Optional[re.Pattern[str]], Tuple[str, ...]]],
    codemode_budget_box: List[int],
) -> Tuple[str, int]:
    new_text = text
    tool_hits = 0
    if waf_on:
        new_text, n, _ = _apply_waf_rules_detailed(new_text, "prompt", custom_rules, literal=True)
        tool_hits += n
    if combined_entry is not None:
        new_text, n = _rewrite_with_combined(combined_entry[0], combined_entry[1], combined_entry[2], new_text)
        tool_hits += n
    if waf_on:
        new_text, cm_n, next_budget = _replace_codemode_within_budget(new_text, codemode_budget_box[0])
        codemode_budget_box[0] = next_budget
        tool_hits += cm_n
    return new_text, tool_hits


def _sanitize_schema_descriptions(
    schema: Any,
    waf_on: bool,
    custom_rules: Tuple[Tuple[str, _LinearGlobMatcher, _LinearGlobMatcher, str, str, str], ...],
    combined_entry: Optional[Tuple[Optional[re.Pattern[str]], Optional[re.Pattern[str]], Tuple[str, ...]]],
    codemode_budget_box: List[int],
    node_budget_box: List[int],
    depth: int = 0,
) -> Tuple[Any, int]:
    if depth > _MAX_SCHEMA_DEPTH or node_budget_box[0] <= 0 or not isinstance(schema, dict):
        return schema, 0
    node_budget_box[0] -= 1

    tool_hits = 0
    out = schema

    def _ensure_copy() -> Dict[str, Any]:
        nonlocal out
        if out is schema:
            out = dict(schema)
        return out

    for text_field in ("description", "title"):
        val = schema.get(text_field)
        if isinstance(val, str) and val:
            new_val, t_n = _sanitize_desc_text(val, waf_on, custom_rules, combined_entry, codemode_budget_box)
            if t_n:
                _ensure_copy()[text_field] = new_val
                tool_hits += t_n

    for dict_key in _SCHEMA_DICT_CONTAINERS:
        mapping = schema.get(dict_key)
        if isinstance(mapping, dict):
            new_map = None
            for sub_name, sub_schema in mapping.items():
                if node_budget_box[0] <= 0:
                    break
                cleaned_sub, t_n = _sanitize_schema_descriptions(
                    sub_schema, waf_on, custom_rules, combined_entry, codemode_budget_box, node_budget_box, depth + 1
                )
                if t_n:
                    if new_map is None:
                        new_map = dict(mapping)
                    new_map[sub_name] = cleaned_sub
                    tool_hits += t_n
            if new_map is not None:
                _ensure_copy()[dict_key] = new_map

    items = schema.get("items")
    if isinstance(items, dict) and node_budget_box[0] > 0:
        cleaned_items, t_n = _sanitize_schema_descriptions(
            items, waf_on, custom_rules, combined_entry, codemode_budget_box, node_budget_box, depth + 1
        )
        if t_n:
            _ensure_copy()["items"] = cleaned_items
            tool_hits += t_n
    elif isinstance(items, list):
        new_items = None
        for idx, sub in enumerate(items):
            if node_budget_box[0] <= 0:
                break
            cleaned_sub, t_n = _sanitize_schema_descriptions(
                sub, waf_on, custom_rules, combined_entry, codemode_budget_box, node_budget_box, depth + 1
            )
            if t_n:
                if new_items is None:
                    new_items = list(items)
                new_items[idx] = cleaned_sub
                tool_hits += t_n
        if new_items is not None:
            _ensure_copy()["items"] = new_items

    for list_key in _SCHEMA_LIST_CONTAINERS:
        variants = schema.get(list_key)
        if isinstance(variants, list):
            new_variants = None
            for idx, sub in enumerate(variants):
                if node_budget_box[0] <= 0:
                    break
                cleaned_sub, t_n = _sanitize_schema_descriptions(
                    sub, waf_on, custom_rules, combined_entry, codemode_budget_box, node_budget_box, depth + 1
                )
                if t_n:
                    if new_variants is None:
                        new_variants = list(variants)
                    new_variants[idx] = cleaned_sub
                    tool_hits += t_n
            if new_variants is not None:
                _ensure_copy()[list_key] = new_variants

    for single_key in _SCHEMA_SINGLE_CONTAINERS:
        sub_obj = schema.get(single_key)
        if isinstance(sub_obj, dict) and node_budget_box[0] > 0:
            cleaned_sub, t_n = _sanitize_schema_descriptions(
                sub_obj, waf_on, custom_rules, combined_entry, codemode_budget_box, node_budget_box, depth + 1
            )
            if t_n:
                _ensure_copy()[single_key] = cleaned_sub
                tool_hits += t_n

    return out, tool_hits


def _sanitize_tool_tuple(
    tools: Tuple[ToolDef, ...],
    settings: PromptProtectionSettings,
    custom_rules: Tuple[Tuple[str, _LinearGlobMatcher, _LinearGlobMatcher, str, str, str], ...],
    combined_entry: Optional[Tuple[Optional[re.Pattern[str]], Optional[re.Pattern[str]], Tuple[str, ...]]],
    cache: Dict[int, Tuple[ToolDef, int]],
) -> Tuple[Tuple[ToolDef, ...], int]:
    if not tools:
        return tools, 0
    waf_on = settings.sanitize_tools_description and settings.waf_rewrite_enabled
    id_entry = combined_entry if settings.sanitize_tools_description else None
    if not waf_on and id_entry is None:
        return tools, 0

    codemode_budget_box = [CODEMODE_PREFIX_CHAR_LIMIT]
    node_budget_box = [_MAX_SCHEMA_NODES]
    out_list: List[ToolDef] = []
    changed = False
    total_tool_hits = 0

    for td in tools:
        td_key = id(td)
        if td_key in cache:
            cached_td, _ = cache[td_key]
            out_list.append(cached_td)
            if cached_td is not td:
                changed = True
            continue

        new_desc = td.description
        new_schema = td.input_schema
        t_hits = 0

        if td.description:
            new_desc, dt = _sanitize_desc_text(
                td.description, waf_on, custom_rules, id_entry, codemode_budget_box
            )
            t_hits += dt

        if isinstance(td.input_schema, dict) and node_budget_box[0] > 0:
            per_tool_cap = min(node_budget_box[0], _MAX_SCHEMA_NODES_PER_TOOL)
            tool_budget_box = [per_tool_cap]
            new_schema, st = _sanitize_schema_descriptions(
                td.input_schema, waf_on, custom_rules, id_entry, codemode_budget_box, tool_budget_box
            )
            consumed = per_tool_cap - tool_budget_box[0]
            node_budget_box[0] = max(0, node_budget_box[0] - consumed)
            t_hits += st

        if t_hits:
            new_td = replace(td, description=new_desc, input_schema=new_schema)
            changed = True
        else:
            new_td = td
        cache[td_key] = (new_td, t_hits)
        total_tool_hits += t_hits
        out_list.append(new_td)

    return (tuple(out_list) if changed else tools), total_tool_hits


# ==========================================================================
# Main Entrypoints
# ==========================================================================

def _classify_message_tracks(messages: Sequence[CanonicalMessage]) -> Tuple[Set[int], int]:
    """Three-track partition matching AGW Issue #3764."""
    first_assistant_idx = len(messages)
    for idx, msg in enumerate(messages):
        if msg.role == "assistant":
            first_assistant_idx = idx
            break

    pre_assistant_text_users: List[int] = []
    for idx in range(first_assistant_idx):
        msg = messages[idx]
        if msg.role == "user" and msg.text:
            pre_assistant_text_users.append(idx)

    if not pre_assistant_text_users:
        return set(), -1
    return set(pre_assistant_text_users[:-1]), pre_assistant_text_users[-1]


def _is_removable_empty_message(msg: CanonicalMessage) -> bool:
    return (
        not (msg.text or "").strip()
        and not msg.images
        and not msg.tool_calls
        and not msg.tool_results
    )


def sanitize_canonical_request(
    req: CanonicalRequest,
    settings: PromptProtectionSettings,
    *,
    system_prompt_mode: str = "meta_append",
) -> Tuple[CanonicalRequest, SanitizeStats]:
    """Run the optional coding-client prompt cleanup pipeline on a CanonicalRequest (copy-on-write, idempotent)."""
    _ = system_prompt_mode  # reserved for callers passing system_prompt_mode
    waf_on = settings.waf_rewrite_enabled
    id_mode = settings.client_identity_mode

    if not waf_on and id_mode == "off" and not settings.sanitize_tools_description:
        return req, SanitizeStats()

    custom_rules = _compile_custom_waf_rules(settings.waf_rewrite_custom_rules) if waf_on else ()
    combined_entry = (
        _build_combined_identity_pattern(_get_client_keywords(settings.client_identity_keywords))
        if id_mode != "off"
        else None
    )

    waf_hits = 0
    identity_hits = 0
    tool_hits = 0

    def _run_identity_pipeline(text: str) -> Tuple[str, int, int]:
        if combined_entry is None or not text:
            return text, 0, 0
        out = text
        local_id = 0
        extra_waf = 0
        out, n = _normalize_identity_declarations(out)
        local_id += n
        out, brand_n = _normalize_competitor_brands(out)
        local_id += brand_n
        if waf_on and brand_n and "google model operational" in out.lower():
            out, post_waf, _ = _apply_waf_rules_detailed(out, "prompt", custom_rules)
            extra_waf += post_waf
        out, n = _rewrite_with_combined(combined_entry[0], combined_entry[1], combined_entry[2], out)
        local_id += n
        if local_id:
            out = _collapse_malformed_punctuation(out)
        return out, local_id, extra_waf

    def _sanitize_system_text(text: str) -> Tuple[str, int, int]:
        if not text:
            return text, 0, 0
        out = text
        local_waf = 0
        if waf_on:
            out, n, _ = _apply_waf_rules_detailed(out, "prompt", custom_rules)
            local_waf += n
        out, local_id, extra_waf = _run_identity_pipeline(out)
        if local_id > 0 and out:
            out, _ = _deduplicate_official_identity_text(out)
        return out, local_id, local_waf + extra_waf

    def _sanitize_content_text(text: str) -> Tuple[str, int]:
        if not waf_on or not text:
            return text, 0
        out, n, _ = _apply_waf_rules_detailed(text, "all", custom_rules)
        return out, n

    def _sanitize_anchored_text(text: str, *, compat_fallback: bool) -> Tuple[str, int, int]:
        if not text:
            return text, 0, 0
        local_id = 0
        local_waf = 0
        lowered = text.lower()
        if "<system" in lowered or "<identity" in lowered:
            blocks = _find_anchored_xml_blocks(text)
            if blocks:
                chunks: List[str] = []
                cursor = 0
                for open_s, open_e, close_s, close_e in blocks:
                    if open_s > cursor:
                        out_seg, out_waf = _sanitize_content_text(text[cursor:open_s])
                        local_waf += out_waf
                        chunks.append(out_seg)
                    cleaned_body, id_n, waf_n = _sanitize_system_text(text[open_e:close_s])
                    local_id += id_n
                    local_waf += waf_n
                    chunks.append(text[open_s:open_e])
                    chunks.append(cleaned_body)
                    chunks.append(text[close_s:close_e])
                    cursor = close_e
                if cursor < len(text):
                    tail_seg, tail_waf = _sanitize_content_text(text[cursor:])
                    local_waf += tail_waf
                    chunks.append(tail_seg)
                return ("".join(chunks) if (local_id or local_waf) else text), local_id, local_waf

        if compat_fallback:
            out = text
            prompt_waf_hits = 0
            if waf_on:
                out, n, prompt_waf_hits = _apply_waf_rules_detailed(out, "prompt", custom_rules)
                local_waf += n
            if combined_entry is not None:
                if prompt_waf_hits > 0:
                    out, n, extra_waf = _run_identity_pipeline(out)
                    local_id += n
                    local_waf += extra_waf
                else:
                    _, decl_n = _normalize_identity_declarations(out)
                    if decl_n > 0:
                        out, n, extra_waf = _run_identity_pipeline(out)
                        local_id += n
                        local_waf += extra_waf
            return out, local_id, local_waf

        out, out_waf = _sanitize_content_text(text)
        return out, 0, out_waf

    def _apply_codemode_pass(sys_text: str, msgs: List[CanonicalMessage]) -> Tuple[str, List[CanonicalMessage], int]:
        if not waf_on:
            return sys_text, msgs, 0
        hits = 0
        cm_budget = CODEMODE_PREFIX_CHAR_LIMIT
        out_sys = sys_text
        if out_sys and cm_budget > 0:
            out_sys, cm_n, cm_budget = _replace_codemode_within_budget(out_sys, cm_budget)
            hits += cm_n
        for idx, msg in enumerate(msgs):
            if cm_budget <= 0:
                break
            if msg.text:
                nt, cm_n, cm_budget = _replace_codemode_within_budget(msg.text, cm_budget)
                if cm_n:
                    hits += cm_n
                    msgs[idx] = replace(msg, text=nt)
        return out_sys, msgs, hits

    # 1) Client system prompt sanitization + official identity singleton deduplication
    new_system_prompt = req.system_prompt
    if new_system_prompt and (waf_on or combined_entry is not None):
        new_system_prompt, id_n, waf_n = _sanitize_system_text(new_system_prompt)
        identity_hits += id_n
        waf_hits += waf_n
        if new_system_prompt:
            new_system_prompt, _ = _deduplicate_official_identity_text(new_system_prompt)
        if not new_system_prompt.strip():
            new_system_prompt = ""
    has_system_prompt = bool(new_system_prompt.strip())

    # 2) Three-track message sanitization (Phase 1: system & leading injection users; Phase 2: anchored & content)
    msgs_list = list(req.messages)
    if msgs_list and (waf_on or combined_entry is not None):
        leading_system_users, anchored_user_idx = _classify_message_tracks(msgs_list)
        removable_indices: Set[int] = set()
        will_remove: Set[int] = set()

        for idx, msg in enumerate(msgs_list):
            if msg.role == "system" or idx in leading_system_users:
                removable_indices.add(idx)
                if msg.text:
                    nt, id_n, waf_n = _sanitize_system_text(msg.text)
                    identity_hits += id_n
                    waf_hits += waf_n
                    if nt != msg.text:
                        msg = replace(msg, text=nt)
                        msgs_list[idx] = msg
                        if _is_removable_empty_message(msg):
                            will_remove.add(idx)

        for idx, msg in enumerate(msgs_list):
            if idx in removable_indices:
                continue
            new_text = msg.text
            if new_text:
                if idx == anchored_user_idx:
                    preceding_cleared = all(i in will_remove for i in range(idx))
                    compat_fallback = (not has_system_prompt) and preceding_cleared
                    new_text, id_n, waf_n = _sanitize_anchored_text(new_text, compat_fallback=compat_fallback)
                    identity_hits += id_n
                    waf_hits += waf_n
                else:
                    new_text, waf_n = _sanitize_content_text(new_text)
                    waf_hits += waf_n

            new_trs = msg.tool_results
            if msg.tool_results and waf_on:
                tr_changed = False
                tr_out: List[ToolResultItem] = []
                for tr in msg.tool_results:
                    if tr.content:
                        c_out, w_n = _sanitize_content_text(tr.content)
                        waf_hits += w_n
                        if c_out != tr.content:
                            tr_out.append(replace(tr, content=c_out))
                            tr_changed = True
                            continue
                    tr_out.append(tr)
                if tr_changed:
                    new_trs = tuple(tr_out)

            if new_text != msg.text or new_trs is not msg.tool_results:
                msgs_list[idx] = replace(msg, text=new_text, tool_results=new_trs)

        # Physically prune emptied system/leading-injection turns while never emptying `messages` completely.
        if will_remove:
            if len(will_remove) >= len(msgs_list):
                will_remove.discard(max(will_remove))
            if will_remove:
                msgs_list = [m for i, m in enumerate(msgs_list) if i not in will_remove]

    # 3) Tool descriptions & nested JSON Schema sanitization
    tool_cache: Dict[int, Tuple[ToolDef, int]] = {}
    new_tools, th1 = _sanitize_tool_tuple(req.tools, settings, custom_rules, combined_entry, tool_cache)
    new_all_tools, th2 = _sanitize_tool_tuple(req.all_tools, settings, custom_rules, combined_entry, tool_cache)
    tool_hits += th1 + th2

    # 4) 20k `codemode` normalization pass
    new_system_prompt, msgs_list, cm_hits = _apply_codemode_pass(new_system_prompt, msgs_list)
    waf_hits += cm_hits

    msgs_tuple = tuple(msgs_list)
    stats = SanitizeStats(
        waf_hits=waf_hits,
        identity_hits=identity_hits,
        tool_hits=tool_hits,
    )
    if (
        new_system_prompt == req.system_prompt
        and msgs_tuple == req.messages
        and new_tools is req.tools
        and new_all_tools is req.all_tools
    ):
        return req, stats

    return (
        replace(
            req,
            system_prompt=new_system_prompt,
            messages=msgs_tuple,
            tools=new_tools,
            all_tools=new_all_tools,
        ),
        stats,
    )


def sanitize_runtime_text(text: str, settings: PromptProtectionSettings) -> Tuple[str, int]:
    """Sanitize incremental runtime text (e.g. resumed SUSPENDED_TOOL results)."""
    if not text:
        return text, 0
    out = text
    waf_hits = 0
    if settings.waf_rewrite_enabled:
        custom_rules = _compile_custom_waf_rules(settings.waf_rewrite_custom_rules)
        out, n, _ = _apply_waf_rules_detailed(out, "all", custom_rules)
        waf_hits += n
        out, cm_n, _ = _replace_codemode_within_budget(out, CODEMODE_PREFIX_CHAR_LIMIT)
        waf_hits += cm_n
    return out, waf_hits


def sanitize_trailing_addendum_text(
    text: str,
    settings: PromptProtectionSettings,
    *,
    items: Sequence[Tuple[str, str]] = (),
) -> str:
    """Sanitize trailing addendum text attached to SUSPENDED_TOOL resumes (handles `[System]:` & `<system*>` blocks)."""
    if not text and not items:
        return text
    waf_on = settings.waf_rewrite_enabled
    id_mode = settings.client_identity_mode
    if not waf_on and id_mode == "off":
        return text

    custom_rules = _compile_custom_waf_rules(settings.waf_rewrite_custom_rules) if waf_on else ()
    combined_entry = (
        _build_combined_identity_pattern(_get_client_keywords(settings.client_identity_keywords))
        if id_mode != "off"
        else None
    )

    def _clean_sys_block(seg: str) -> str:
        out_s = seg
        if waf_on:
            out_s, _, _ = _apply_waf_rules_detailed(out_s, "prompt", custom_rules)
        if combined_entry is not None and out_s:
            local_id = 0
            out_s, n = _normalize_identity_declarations(out_s)
            local_id += n
            out_s, brand_n = _normalize_competitor_brands(out_s)
            local_id += brand_n
            if waf_on and brand_n and "google model operational" in out_s.lower():
                out_s, _, _ = _apply_waf_rules_detailed(out_s, "prompt", custom_rules)
            out_s, n = _rewrite_with_combined(combined_entry[0], combined_entry[1], combined_entry[2], out_s)
            local_id += n
            if local_id:
                out_s = _collapse_malformed_punctuation(out_s)
                out_s, _ = _deduplicate_official_identity_text(out_s)
        return out_s

    def _clean_user_seg(seg: str) -> str:
        low = seg.lower()
        if "<system" in low or "<identity" in low:
            blocks = _find_anchored_xml_blocks(seg)
            if blocks:
                chunks: List[str] = []
                cursor = 0
                for open_s, open_e, close_s, close_e in blocks:
                    if open_s > cursor:
                        pre_s = seg[cursor:open_s]
                        if waf_on:
                            pre_s, _, _ = _apply_waf_rules_detailed(pre_s, "all", custom_rules)
                        chunks.append(pre_s)
                    chunks.append(seg[open_s:open_e])
                    chunks.append(_clean_sys_block(seg[open_e:close_s]))
                    chunks.append(seg[close_s:close_e])
                    cursor = close_e
                if cursor < len(seg):
                    tail_s = seg[cursor:]
                    if waf_on:
                        tail_s, _, _ = _apply_waf_rules_detailed(tail_s, "all", custom_rules)
                    chunks.append(tail_s)
                return "".join(chunks)
        if waf_on:
            seg, _, _ = _apply_waf_rules_detailed(seg, "all", custom_rules)
        return seg

    cleaned_segments: List[str] = []
    if items:
        for role, raw_seg in items:
            if not raw_seg or not raw_seg.strip():
                continue
            if role == "system":
                body = _clean_sys_block(raw_seg)
                if body.strip():
                    cleaned_segments.append(f"[System]: {body}")
            else:
                cleaned_segments.append(_clean_user_seg(raw_seg))
    else:
        for seg in text.split("\n\n"):
            if seg.startswith("[System]: "):
                body = _clean_sys_block(seg[len("[System]: ") :])
                if body.strip():
                    cleaned_segments.append(f"[System]: {body}")
                continue
            cleaned_segments.append(_clean_user_seg(seg))

    out = "\n\n".join(s for s in cleaned_segments if s)
    if waf_on and out:
        out, _, _ = _replace_codemode_within_budget(out, CODEMODE_PREFIX_CHAR_LIMIT)
    return out

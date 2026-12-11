"""Pure protocol translators between OpenAI/Anthropic HTTP APIs and ACP v1."""

from __future__ import annotations

import base64
import collections
import hashlib
import html
import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

log = logging.getLogger("agw_acp.translators")


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _is_finite_json_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _is_finite_json_value(val: Any, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if val is None or isinstance(val, (bool, str, int)):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    if isinstance(val, list):
        return all(_is_finite_json_value(x, depth + 1) for x in val)
    if isinstance(val, dict):
        return all(isinstance(k, str) and _is_finite_json_value(v, depth + 1) for k, v in val.items())
    return False

_THOUGHT_SUFFIXES = ("xhigh", "high", "medium", "low", "max")
_DATA_URL_IMAGE_RE = re.compile(
    r"^data:(image/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=\r\n]+)$",
    re.IGNORECASE,
)
_ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
_SAFE_TOOL_CHAR_RE = re.compile(r"[^A-Za-z0-9_-]")
_DROP_SCHEMA_KEYS = frozenset({"$schema", "$id", "examples", "title", "default", "const"})


@dataclass(frozen=True)
class ModelSpec:
    """Resolved ACP model ID and thought_level."""

    requested_model: str
    acp_model: str
    thought_level: Optional[str]


def parse_model_spec(
    requested_model: str,
    *,
    default_model: str = "gemini-4-carbon",
    default_thought_level: str = "low",
    explicit_effort: Optional[str] = None,
) -> ModelSpec:
    """Parse an OpenAI/Anthropic/Gemini model slug into ACP `(model, thought_level)` config values.

    Examples:
        "gemini-4-neon-xhigh" -> ("gemini-4-neon", "xhigh")
        "claude-opus-5-5" -> ("claude-opus-5-5", default_thought_level)
        "gemini-pro-orchestrator-neon" -> ("gemini-pro-orchestrator-neon", None)
    """
    raw = (requested_model or "").strip() or default_model
    stripped = raw
    normalized = stripped.lower()
    effort = (explicit_effort or "").strip().lower() or None

    # Orchestrator slugs do not carry a thought_level suffix.
    if normalized.startswith("gemini-pro-orchestrator"):
        return ModelSpec(
            requested_model=raw,
            acp_model=stripped,
            thought_level=effort,
        )

    base_model = stripped
    parsed_effort: Optional[str] = None
    for suffix in _THOUGHT_SUFFIXES:
        token = f"-{suffix}"
        if normalized.endswith(token) and len(stripped) > len(token):
            base_model = stripped[: -len(token)]
            parsed_effort = suffix
            break

    final_effort = effort or parsed_effort or default_thought_level
    return ModelSpec(
        requested_model=raw,
        acp_model=base_model,
        thought_level=final_effort,
    )


def map_anthropic_thinking_to_effort(thinking: Any) -> Optional[str]:
    """Map Anthropic `thinking` request object to an ACP `thought_level`."""
    if not isinstance(thinking, dict):
        return None
    t_type = str(thinking.get("type") or "").strip().lower()
    if t_type == "disabled":
        return "low"
    if t_type in ("enabled", "adaptive"):
        budget = thinking.get("budget_tokens")
        if _is_finite_json_number(budget):
            if budget <= 2048:
                return "low"
            if budget <= 8192:
                return "medium"
            if budget <= 24576:
                return "high"
            return "xhigh"
        return "medium"
    return None


def map_gemini_thinking_to_effort(gen_cfg: Any) -> Optional[str]:
    """Map Gemini `generationConfig.thinkingConfig` (`thinkingLevel` / `thinkingBudget`) to an ACP `thought_level`."""
    if not isinstance(gen_cfg, dict):
        return None
    tcfg = gen_cfg.get("thinkingConfig")
    if not isinstance(tcfg, dict):
        tcfg = gen_cfg.get("thinking_config")
    if not isinstance(tcfg, dict):
        return None
    level = tcfg.get("thinkingLevel") or tcfg.get("thinking_level")
    if isinstance(level, str):
        norm = level.strip().lower()
        if norm in ("minimal", "none", "off", "low"):
            return "low"
        if norm == "medium":
            return "medium"
        if norm == "high":
            return "high"
        if norm in ("xhigh", "max"):
            return norm
    budget = tcfg.get("thinkingBudget") if "thinkingBudget" in tcfg else tcfg.get("thinking_budget")
    if _is_finite_json_number(budget):
        if budget < 0:
            return None  # -1 = dynamic thinking (use model default)
        if budget <= 2048:
            return "low"
        if budget <= 8192:
            return "medium"
        if budget <= 24576:
            return "high"
        return "xhigh"
    return None


@dataclass(frozen=True)
class ToolDef:
    """Normalized external tool definition."""

    original_name: str
    mcp_name: str
    description: str
    input_schema: Dict[str, Any]
    oneshot: bool = False


def _extract_tool_oneshot_flag(*objs: Any) -> bool:
    """Detect opt-in single-shot tool annotation (`x-agw-oneshot: true`) on raw tool definitions."""
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        if obj.get("x-agw-oneshot") is True:
            return True
        ann = obj.get("annotations")
        if isinstance(ann, dict) and ann.get("x-agw-oneshot") is True:
            return True
    return False


class ToolNameMapper:
    """Bi-directional collision-safe mapper between caller tool names and MCP-safe tool names."""

    def __init__(self, server_name: str = "vt"):
        self.server_name = server_name
        self._orig_to_mcp: Dict[str, str] = {}
        self._mcp_to_orig: Dict[str, str] = {}

    def register(self, original_name: str) -> str:
        name = (original_name or "").strip()
        if not name:
            raise ValueError("Tool name must not be empty")
        if name in self._orig_to_mcp:
            return self._orig_to_mcp[name]

        cleaned = _SAFE_TOOL_CHAR_RE.sub("_", name).strip("_") or "tool"
        if not cleaned[0].isalpha() and cleaned[0] != "_":
            cleaned = f"t_{cleaned}"
        candidate = cleaned[:64]

        if candidate in self._mcp_to_orig and self._mcp_to_orig[candidate] != name:
            digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
            candidate = f"{cleaned[:55]}_{digest}"
            counter = 1
            while candidate in self._mcp_to_orig and self._mcp_to_orig[candidate] != name:
                suffix = f"_{digest}_{counter}"
                candidate = f"{cleaned[: max(1, 64 - len(suffix))]}{suffix}"
                counter += 1

        self._orig_to_mcp[name] = candidate
        self._mcp_to_orig[candidate] = name
        return candidate

    def to_original(self, mcp_name: str) -> str:
        raw = (mcp_name or "").strip()
        if raw in self._mcp_to_orig:
            return self._mcp_to_orig[raw]
        prefix = f"mcp_{self.server_name}_"
        if raw.startswith(prefix):
            stripped = raw[len(prefix) :]
            if stripped in self._mcp_to_orig:
                return self._mcp_to_orig[stripped]
        return raw


_SCHEMA_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE: "collections.OrderedDict[Tuple[int, int, bool, str], str]" = collections.OrderedDict()
_SCHEMA_CACHE_MAX_ENTRIES = 512


def sanitize_json_schema(
    schema: Any,
    *,
    max_nodes: int = 2000,
    max_depth: int = 16,
    force_root_object: bool = True,
) -> Dict[str, Any]:
    """Sanitize a JSON Schema for MCP / Antigravity ACP compatibility with strict node/depth caps and LRU cache."""
    cache_key: Optional[Tuple[int, int, bool, str]] = None
    if isinstance(schema, dict):
        try:
            raw_ser = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            cache_key = (max_nodes, max_depth, bool(force_root_object), hashlib.sha256(raw_ser.encode("utf-8")).hexdigest())
        except (TypeError, ValueError, RecursionError):
            cache_key = None
        if cache_key is not None:
            cached_json: Optional[str] = None
            with _SCHEMA_CACHE_LOCK:
                cached_json = _SCHEMA_CACHE.get(cache_key)
                if cached_json is not None:
                    _SCHEMA_CACHE.move_to_end(cache_key)
            if cached_json is not None:
                return json.loads(cached_json)

    budget = [max_nodes]

    def _clean(node: Any, depth: int) -> Any:
        if budget[0] <= 0 or depth > max_depth:
            return {"type": "string"}
        budget[0] -= 1

        if not isinstance(node, dict):
            return {"type": "string"}

        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k in _DROP_SCHEMA_KEYS:
                continue
            if k == "type":
                if isinstance(v, list):
                    non_null = [t.strip().lower() for t in v if isinstance(t, str) and t.strip().lower() != "null"]
                    out["type"] = non_null[0] if non_null else "string"
                elif isinstance(v, str):
                    out["type"] = v.strip().lower() or "string"
            elif k == "properties" and isinstance(v, dict):
                props: Dict[str, Any] = {}
                for pk, pv in v.items():
                    if budget[0] <= 0:
                        break
                    if isinstance(pk, str):
                        props[pk] = _clean(pv, depth + 1)
                out["properties"] = props
            elif k == "items":
                if isinstance(v, dict):
                    out["items"] = _clean(v, depth + 1)
                elif isinstance(v, list) and v:
                    out["items"] = _clean(v[0], depth + 1)
            elif k == "required" and isinstance(v, list):
                out["required"] = [str(x) for x in v if isinstance(x, str)]
            elif k == "enum" and isinstance(v, list):
                clean_enum = [item for item in v[:100] if _is_finite_json_value(item)]
                if clean_enum:
                    out["enum"] = clean_enum
            elif k == "description" and isinstance(v, str):
                out["description"] = v
            elif k == "additionalProperties":
                if isinstance(v, bool):
                    out["additionalProperties"] = v
                elif isinstance(v, dict):
                    out["additionalProperties"] = _clean(v, depth + 1)
            elif k in ("anyOf", "oneOf") and isinstance(v, list) and v:
                # Collapse nullable union [T, {"type": "null"}] to T for strict MCP validators.
                non_null_branches = [
                    b for b in v if not (isinstance(b, dict) and b.get("type") == "null")
                ]
                chosen = non_null_branches[0] if non_null_branches else v[0]
                merged = _clean(chosen, depth + 1)
                if isinstance(merged, dict):
                    for mk, mv in merged.items():
                        out.setdefault(mk, mv)
            elif k in ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "pattern", "format"):
                if isinstance(v, str) or _is_finite_json_number(v):
                    out[k] = v

        if "properties" in out and "type" not in out:
            out["type"] = "object"
        if "properties" in out and "required" in out and isinstance(out["properties"], dict):
            kept_props = out["properties"]
            filtered_req = [req_key for req_key in out["required"] if req_key in kept_props]
            if filtered_req:
                out["required"] = filtered_req
            else:
                out.pop("required", None)
        return out or {"type": "object", "properties": {}}

    cleaned = _clean(schema if isinstance(schema, dict) else {}, 0)
    if not isinstance(cleaned, dict):
        cleaned = {"type": "object", "properties": {}}
    if force_root_object:
        if cleaned.get("type") != "object":
            cleaned["type"] = "object"
        if "properties" not in cleaned or not isinstance(cleaned["properties"], dict):
            cleaned["properties"] = {}
    if cache_key is not None:
        try:
            serialized = json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            with _SCHEMA_CACHE_LOCK:
                _SCHEMA_CACHE[cache_key] = serialized
                _SCHEMA_CACHE.move_to_end(cache_key)
                while len(_SCHEMA_CACHE) > _SCHEMA_CACHE_MAX_ENTRIES:
                    _SCHEMA_CACHE.popitem(last=False)
        except (TypeError, ValueError):
            pass
    return cleaned


@dataclass(frozen=True)
class ImageBlock:
    """Validated base64 image block compatible with ACP promptCapabilities.image."""

    mime_type: str
    data_b64: str


@dataclass(frozen=True)
class ToolCallRecord:
    """Captured or historical tool invocation."""

    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass(frozen=True)
class ToolResultItem:
    """Client-provided tool result matched by tool_call_id."""

    call_id: str
    content: str
    is_error: bool = False


def sanitize_client_session_key(raw: Any) -> str:
    """Normalize an optional client-supplied session affinity key (strip whitespace/control chars, max 256 chars)."""
    if not isinstance(raw, str):
        return ""
    cleaned = "".join(ch for ch in raw.strip() if ord(ch) >= 0x20 and ord(ch) != 0x7F)
    return cleaned[:256]


def _compact_b64_digest(raw_b64: Any) -> str:
    """Return the 16-hex SHA-256 prefix matching ImageBlock.data_b64 without full base64 decoding."""
    if not isinstance(raw_b64, str) or not raw_b64:
        return "omitted"
    compact = "".join(raw_b64.split())
    if not compact:
        return "omitted"
    return hashlib.sha256(compact.encode("ascii", errors="ignore")).hexdigest()[:16]


def _extract_openai_image_digest(part: Dict[str, Any]) -> str:
    img_obj = part.get("image_url")
    url = img_obj.get("url") if isinstance(img_obj, dict) else (img_obj if isinstance(img_obj, str) else "")
    if not isinstance(url, str) or not url:
        return "omitted"
    comma = url.find(",")
    return _compact_b64_digest(url[comma + 1 :] if comma >= 0 else url)


def _canonical_msg_hash_entry(m: "CanonicalMessage", *, normalize_assistant_ws: bool = False) -> Dict[str, Any]:
    if m.image_digests:
        digests = list(m.image_digests)
    else:
        digests = [hashlib.sha256(img.data_b64.encode("ascii")).hexdigest()[:16] for img in m.images]
    text_val = m.hash_text if m.hash_text is not None else m.text
    if normalize_assistant_ws and m.role == "assistant":
        text_val = text_val.rstrip()
    return {
        "role": m.role,
        "text": text_val,
        "images": digests,
        "tool_calls": [
            {"id": tc.call_id, "name": tc.name, "args": tc.arguments}
            for tc in m.tool_calls
        ],
        "tool_results": [
            {"id": tr.call_id, "content": tr.content, "err": tr.is_error}
            for tr in m.tool_results
        ],
    }


@dataclass(frozen=True)
class CanonicalMessage:
    """Normalized chat message across OpenAI and Anthropic formats."""

    role: str  # "system" | "user" | "assistant" | "tool"
    text: str = ""
    images: Tuple[ImageBlock, ...] = ()
    tool_calls: Tuple[ToolCallRecord, ...] = ()
    tool_results: Tuple[ToolResultItem, ...] = ()
    # Original 16-hex SHA-256 image digests captured BEFORE `history_keep_images` pruning for stable prefix hashing.
    image_digests: Tuple[str, ...] = ()
    # Exact inbound text excluding only gateway-inserted `[historical image omitted]` placeholders (None when no image pruned).
    hash_text: Optional[str] = None


@dataclass(frozen=True)
class CanonicalRequest:
    """Unified internal request consumed by SessionManager."""

    protocol: str  # "openai" | "anthropic" | "gemini"
    model_spec: ModelSpec
    system_prompt: str
    messages: Tuple[CanonicalMessage, ...]
    tools: Tuple[ToolDef, ...]
    tool_mapper: ToolNameMapper
    stream: bool
    include_usage: Optional[bool] = None
    trailing_tool_results: Tuple[ToolResultItem, ...] = ()
    trailing_addendum_text: str = ""
    trailing_addendum_items: Tuple[Tuple[str, str], ...] = ()
    trailing_addendum_has_images: bool = False
    tools_fingerprint: str = ""
    tool_choice_mode: str = "auto"  # "auto" | "none" | "required" | "tool"
    tool_choice_name: str = ""
    response_format_instruction: str = ""
    all_tools: Tuple[ToolDef, ...] = ()
    api_token_id: str = ""
    client_session_key: str = ""

    def system_prompt_hash(self) -> str:
        """Return a short SHA-256 digest of the trimmed system prompt (zero plaintext retention)."""
        return hashlib.sha256(self.system_prompt.strip().encode("utf-8")).hexdigest()[:16]

    def conversation_root_key(self) -> Tuple[str, bool]:
        """Return `(sha256_hex, is_explicit)` tenant-scoped key for multi-turn account stickiness.

        Single-turn requests without an explicit client session key return `("", False)` so one-off
        calls stay evenly load-balanced across accounts.
        """
        explicit_key = sanitize_client_session_key(self.client_session_key)
        if explicit_key:
            blob = json.dumps(["explicit", self.api_token_id, explicit_key], ensure_ascii=False)
            return hashlib.sha256(blob.encode("utf-8")).hexdigest(), True
        if len(self.messages) < 2:
            return "", False
        for m in self.messages:
            if m.role != "user":
                continue
            entry = _canonical_msg_hash_entry(m, normalize_assistant_ws=False)
            if entry["text"].strip() or entry["images"]:
                blob = json.dumps(
                    ["first_user", self.api_token_id, entry["text"].strip(), entry["images"]],
                    ensure_ascii=False,
                )
                return hashlib.sha256(blob.encode("utf-8")).hexdigest(), False
        return "", False

    def prefix_hash(
        self,
        *,
        include_thought_level: bool = True,
        normalize_assistant_ws: bool = False,
    ) -> str:
        """Hash everything before the final user message for multi-turn session reuse."""
        if not self.messages:
            return ""
        prefix = [_canonical_msg_hash_entry(m, normalize_assistant_ws=normalize_assistant_ws) for m in self.messages[:-1]]
        payload: Dict[str, Any] = {
            "model": self.model_spec.acp_model,
            "system": self.system_prompt,
            "tools": self.tools_fingerprint,
            "tool_choice": [self.tool_choice_mode, self.tool_choice_name],
            "response_format": self.response_format_instruction,
            "api_token_id": self.api_token_id,
            "prefix": prefix,
        }
        if include_thought_level:
            payload["thought_level"] = self.model_spec.thought_level
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def full_history_hash(
        self,
        assistant_text: str = "",
        assistant_tool_calls: Sequence[ToolCallRecord] = (),
        *,
        include_thought_level: bool = True,
        normalize_assistant_ws: bool = False,
    ) -> str:
        """Hash the full conversation state AFTER appending the assistant turn (used to key idle sessions)."""
        all_msgs = list(self.messages) + [
            CanonicalMessage(
                role="assistant",
                text=assistant_text,
                tool_calls=tuple(assistant_tool_calls),
            )
        ]
        serialized = [_canonical_msg_hash_entry(m, normalize_assistant_ws=normalize_assistant_ws) for m in all_msgs]
        payload: Dict[str, Any] = {
            "model": self.model_spec.acp_model,
            "system": self.system_prompt,
            "tools": self.tools_fingerprint,
            "tool_choice": [self.tool_choice_mode, self.tool_choice_name],
            "response_format": self.response_format_instruction,
            "api_token_id": self.api_token_id,
            "prefix": serialized,
        }
        if include_thought_level:
            payload["thought_level"] = self.model_spec.thought_level
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _validate_base64_image(mime_type: str, raw_b64: str, max_image_bytes: int) -> Tuple[ImageBlock, int]:
    mime = (mime_type or "").strip().lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in _ALLOWED_IMAGE_MIMES:
        raise ValueError(f"Unsupported image MIME type: {mime_type!r}")
    if not isinstance(raw_b64, str):
        raise ValueError("Image base64 payload must be a string")
    # Pre-check raw string length BEFORE allocating via re.sub to prevent whitespace-padding DoS.
    if len(raw_b64) > (max_image_bytes * 4) // 3 + 65536:
        raise ValueError(f"Image exceeds max_image_bytes ({max_image_bytes})")
    compact = re.sub(r"\s+", "", raw_b64)
    if not compact:
        raise ValueError("Empty base64 image payload")
    if (len(compact) * 3) // 4 > max_image_bytes + 4:
        raise ValueError(f"Image exceeds max_image_bytes ({max_image_bytes})")
    try:
        decoded = base64.b64decode(compact, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if len(decoded) > max_image_bytes:
        raise ValueError(f"Image exceeds max_image_bytes ({max_image_bytes})")
    return ImageBlock(mime_type=mime, data_b64=compact), len(decoded)


_MAX_TEXT_DOC_BYTES = 4 * 1024 * 1024


def _extract_text_from_block(item: Any, *, depth: int = 0, max_depth: int = 16) -> Optional[str]:
    """Extract readable text from OpenAI/Anthropic/MCP content blocks with bounded nesting depth."""
    if depth > max_depth:
        raise ValueError("Content nesting exceeds maximum depth")
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return None
    itype = str(item.get("type") or "").strip().lower()
    if itype in ("text", "input_text", "output_text"):
        txt = item.get("text")
        if isinstance(txt, str):
            return txt
        content = item.get("content")
        if isinstance(content, str):
            return content
        return None
    if itype == "refusal" and isinstance(item.get("refusal"), str):
        return item["refusal"]
    if itype == "document":
        src = item.get("source")
        if isinstance(src, dict):
            stype = str(src.get("type") or "").strip().lower()
            if stype == "text" and isinstance(src.get("data"), str):
                return src["data"]
            if stype == "content" and src.get("content") is not None:
                return _flatten_content_to_text(src.get("content"), depth=depth + 1, max_depth=max_depth)
            if stype == "base64" and isinstance(src.get("data"), str):
                mtype = str(src.get("media_type") or "").split(";", 1)[0].strip().lower()
                if mtype.startswith("text/") or mtype in ("application/json", "application/xml"):
                    raw_b64 = src["data"]
                    if len(raw_b64) <= (_MAX_TEXT_DOC_BYTES * 4) // 3 + 65536:
                        try:
                            return base64.b64decode(raw_b64).decode("utf-8", errors="replace")
                        except Exception:
                            return None
        if isinstance(item.get("text"), str):
            return item["text"]
        return None
    if itype == "resource":
        res = item.get("resource")
        if isinstance(res, dict) and isinstance(res.get("text"), str):
            return res["text"]
        if isinstance(item.get("text"), str):
            return item["text"]
        return None
    if itype in ("image", "image_url", "tool_use", "tool_result", "thinking", "redacted_thinking"):
        return None
    if isinstance(item.get("text"), str):
        return item["text"]
    if isinstance(item.get("content"), (str, list)):
        return _flatten_content_to_text(item["content"], depth=depth + 1, max_depth=max_depth)
    return None


def _flatten_content_to_text(content: Any, *, depth: int = 0, max_depth: int = 16) -> str:
    if depth > max_depth:
        raise ValueError("Content nesting exceeds maximum depth")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and str(item.get("type") or "").strip().lower() in ("image_url", "image"):
                parts.append("[image]")
                continue
            extracted = _extract_text_from_block(item, depth=depth + 1, max_depth=max_depth)
            if extracted:
                parts.append(extracted)
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False, allow_nan=False)
    return str(content)


_MAX_TOOLS_PAYLOAD_BYTES = 16 * 1024 * 1024
MCP_EAGER_DESC_LIMIT = 1200


def _collect_schema_overflow_descriptions(schema: Any, *, prefix: str = "", limit: int = MCP_EAGER_DESC_LIMIT) -> List[Tuple[str, str]]:
    """Collect any JSON Schema property descriptions that exceed `limit` so they can be bridged verbatim into prompt."""
    found: List[Tuple[str, str]] = []
    if not isinstance(schema, dict):
        return found
    desc = schema.get("description")
    if isinstance(desc, str) and len(desc) > limit:
        found.append((prefix or "$root", desc))
    props = schema.get("properties")
    if isinstance(props, dict):
        for k, v in props.items():
            sub_prefix = f"{prefix}.{k}" if prefix else str(k)
            found.extend(_collect_schema_overflow_descriptions(v, prefix=sub_prefix, limit=limit))
    items = schema.get("items")
    if isinstance(items, dict):
        found.extend(_collect_schema_overflow_descriptions(items, prefix=f"{prefix}[]" if prefix else "[]", limit=limit))
    add_props = schema.get("additionalProperties")
    if isinstance(add_props, dict):
        found.extend(
            _collect_schema_overflow_descriptions(
                add_props,
                prefix=f"{prefix}.*" if prefix else "*",
                limit=limit,
            )
        )
    return found


def compact_schema_for_mcp(schema: Any, *, tool_name: str, limit: int = MCP_EAGER_DESC_LIMIT) -> Dict[str, Any]:
    """Return a copy of JSON Schema with overlong descriptions compacted so agy acp never demotes the MCP tool to Lazy."""
    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            out: Dict[str, Any] = {}
            for k, v in node.items():
                if k == "description" and isinstance(v, str) and len(v) > limit:
                    out[k] = (
                        f"{v[:300]}...\n"
                        f"[Full field description for tool `{tool_name}` is provided verbatim in <tool_specifications>.]"
                    )
                else:
                    out[k] = _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(x) for x in node]
        return node

    res = _walk(schema)
    return res if isinstance(res, dict) else {"type": "object", "properties": {}}


def compact_tool_description_for_mcp(tool: ToolDef, *, limit: int = MCP_EAGER_DESC_LIMIT) -> str:
    """Keep MCP tools/list description compact so agy acp keeps the tool Eager while full text lives in <tool_specifications>."""
    if len(tool.description) <= limit:
        return tool.description
    return (
        f"{tool.description[:400]}...\n"
        f"[Full untruncated description ({len(tool.description)} chars) for tool `{tool.original_name}` "
        "is provided verbatim inside <tool_specifications> in the prompt context.]"
    )


_GATEWAY_FRAME_TAG_RE = re.compile(
    r"<\s*(/?\s*(?:conversation_history|system_instructions|current_turn_context|"
    r"tool_specifications)(?=\s|>|/|$)[^>]*)>",
    re.IGNORECASE,
)
_TOOL_SPEC_CONTAINER_TAG_RE = re.compile(
    r"<\s*(/?\s*(?:conversation_history|system_instructions|current_turn_context|"
    r"tool_specifications|tool|parameter_description)(?=\s|>|/|$)[^>]*)>",
    re.IGNORECASE,
)
_GATEWAY_ROLE_LINE_RE = re.compile(
    r"^([ \t]*)\[(User|Assistant|System|ToolResult(?:\s+id=[^\]]*)?|"
    r"AssistantToolCall(?:\s*\(already executed\))?(?:\s+[^\]]*)?)\]:",
    re.MULTILINE,
)
_HEADER_TOKEN_UNSAFE_RE = re.compile(r"[\r\n\[\]<>\x00-\x1f\x7f]")


def _sanitize_header_token(val: str) -> str:
    """Strip control, bracket, angle-bracket, and newline characters from call_id and tool name headers."""
    return _HEADER_TOKEN_UNSAFE_RE.sub("_", val)


def _neutralize_gateway_frame_delimiters(text: str, *, escape_role_lines: bool = True) -> str:
    """Neutralize gateway-reserved XML frame tags and line-start role markers without altering normal code/JSX/custom XML text."""
    if not text:
        return text
    out = text
    if "<" in out:
        out = _GATEWAY_FRAME_TAG_RE.sub(lambda m: f"&lt;{m.group(1)}&gt;", out)
    if escape_role_lines and "[" in out:
        out = _GATEWAY_ROLE_LINE_RE.sub(r"\1\\[\2]:", out)
    return out


def _escape_tool_spec_container_tags(text: str) -> str:
    """Neutralize embedded `<tool_specifications>` / `<tool>` / `<parameter_description>` boundary tags."""
    if not text or "<" not in text:
        return text
    return _TOOL_SPEC_CONTAINER_TAG_RE.sub(lambda m: f"&lt;{m.group(1)}&gt;", text)


def build_overflow_tool_specifications(
    tools: Sequence[ToolDef],
    *,
    limit: int = MCP_EAGER_DESC_LIMIT,
    text_transform: Optional[Callable[[str], str]] = None,
) -> str:
    """Build `<tool_specifications>` block containing full untruncated descriptions for any tool exceeding `limit`."""
    sections: List[str] = []
    for t in tools:
        schema_overflows = _collect_schema_overflow_descriptions(t.input_schema, limit=limit)
        if len(t.description) <= limit and not schema_overflows:
            continue
        safe_name = html.escape(t.original_name, quote=True)
        lines: List[str] = [f'<tool name="{safe_name}">']
        if t.description:
            desc_body = text_transform(t.description) if text_transform else t.description
            lines.append(_escape_tool_spec_container_tags(desc_body))
        for field_path, field_desc in schema_overflows:
            safe_path = html.escape(field_path, quote=True)
            lines.append(f'<parameter_description path="{safe_path}">')
            field_body = text_transform(field_desc) if text_transform else field_desc
            lines.append(_escape_tool_spec_container_tags(field_body))
            lines.append("</parameter_description>")
        lines.append("</tool>")
        sections.append("\n".join(lines))
    if not sections:
        return ""
    return "<tool_specifications>\n" + "\n\n".join(sections) + "\n</tool_specifications>"


def _compute_tools_fingerprint(
    tools: Sequence[ToolDef],
    *,
    all_tools: Optional[Sequence[ToolDef]] = None,
    max_bytes: int = _MAX_TOOLS_PAYLOAD_BYTES,
) -> str:
    ref_tools = tuple(all_tools) if all_tools is not None else tuple(tools)
    if not tools and not ref_tools:
        return ""
    def _ser(items: Sequence[ToolDef]) -> List[Dict[str, Any]]:
        return [
            {
                "orig": t.original_name,
                "mcp": t.mcp_name,
                "desc": t.description,
                "schema": t.input_schema,
            }
            for t in items
        ]

    payload: Any = (
        _ser(tools)
        if tuple(tools) == ref_tools
        else {"callable": [t.original_name for t in tools], "declared": _ser(ref_tools)}
    )
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"Aggregate tools declaration payload exceeds {max_bytes} bytes")
    return hashlib.sha256(encoded).hexdigest()


def _is_anthropic_pure_tool_result_msg(msg: Dict[str, Any]) -> bool:
    """Return True when an Anthropic role='user' message carries only tool_result blocks (no images or user text)."""
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    has_tool_result = False
    for block in content:
        if isinstance(block, str):
            if block.strip():
                return False
            continue
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype == "tool_result":
            has_tool_result = True
        elif btype == "image":
            return False
        else:
            extracted = _extract_text_from_block(block)
            if extracted is not None and extracted.strip():
                return False
    return has_tool_result


def _select_kept_historical_image_coords(
    raw_messages: Sequence[Any],
    *,
    image_part_type: str,
    history_keep_images: int,
    max_images: int,
) -> Tuple[int, Optional[Set[Tuple[int, int]]]]:
    """Compute `(last_user_idx, kept_hist_image_coords)` for the multi-turn image sliding window.

    - The latest real user message (`last_user_idx`, skipping Anthropic pure-`tool_result` role='user' wrappers)
      ALWAYS preserves all its images (so single-message >max_images still 400s).
    - Earlier user messages keep only the most recent `min(history_keep_images, max(0, max_images - latest_images))`
      images; older historical images are replaced with `[historical image omitted]` before base64 decoding.
    - `history_keep_images < 0` disables pruning (`kept_hist_image_coords = None`).
    """
    last_user_idx = -1
    for idx in range(len(raw_messages) - 1, -1, -1):
        msg = raw_messages[idx]
        if isinstance(msg, dict) and str(msg.get("role") or "").strip().lower() == "user":
            if image_part_type == "image" and _is_anthropic_pure_tool_result_msg(msg):
                continue
            last_user_idx = idx
            break
    if history_keep_images < 0 or last_user_idx <= 0:
        return last_user_idx, None

    latest_img_count = 0
    latest_msg = raw_messages[last_user_idx]
    latest_content = latest_msg.get("content") if isinstance(latest_msg, dict) else None
    if isinstance(latest_content, list):
        for part in latest_content:
            if isinstance(part, dict) and str(part.get("type") or "").strip().lower() == image_part_type:
                latest_img_count += 1

    hist_coords: List[Tuple[int, int]] = []
    for m_idx in range(last_user_idx):
        msg = raw_messages[m_idx]
        if not isinstance(msg, dict) or str(msg.get("role") or "").strip().lower() != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for p_idx, part in enumerate(content):
            if isinstance(part, dict) and str(part.get("type") or "").strip().lower() == image_part_type:
                hist_coords.append((m_idx, p_idx))

    effective_keep = min(history_keep_images, max(0, max_images - latest_img_count))
    if effective_keep <= 0:
        return last_user_idx, set()
    return last_user_idx, set(hist_coords[-effective_keep:])


def _check_json_depth(val: Any, *, max_depth: int = 32) -> None:
    """Iteratively verify JSON value nesting depth without risking Python RecursionError."""
    stack: List[Tuple[Any, int]] = [(val, 0)]
    visited = 0
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("JSON nesting exceeds maximum depth")
        visited += 1
        if visited > 50_000:
            raise ValueError("JSON payload exceeds maximum structural complexity")
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))


def _parse_tool_arguments(raw_args: Any, *, max_depth: int = 32) -> Dict[str, Any]:
    """Parse tool-call JSON arguments safely (handles RecursionError and enforces depth bounds -> ValueError/400)."""
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped, parse_constant=_reject_non_finite_json)
        except RecursionError as exc:
            raise ValueError("Tool arguments nesting exceeds maximum depth") from exc
        except (json.JSONDecodeError, ValueError):
            return {"_raw": raw_args}
        _check_json_depth(parsed, max_depth=max_depth)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    if isinstance(raw_args, dict):
        _check_json_depth(raw_args, max_depth=max_depth)
        return dict(raw_args)
    return {}


def _collect_trailing_tool_results(
    messages: Sequence[CanonicalMessage],
) -> Tuple[Tuple[ToolResultItem, ...], str, Tuple[Tuple[str, str], ...], bool]:
    """Collect trailing contiguous tool results plus any post-tool user/system addendum across OpenAI/Anthropic/Gemini."""
    trailing_results: List[ToolResultItem] = []
    trailing_addendum_parts: List[str] = []
    trailing_addendum_items: List[Tuple[str, str]] = []
    trailing_addendum_has_images = False
    idx = len(messages) - 1
    while idx >= 0 and messages[idx].role in ("user", "system") and not messages[idx].tool_results:
        if messages[idx].images:
            trailing_addendum_has_images = True
        if messages[idx].text.strip():
            prefix = "[System]: " if messages[idx].role == "system" else ""
            trailing_addendum_parts.append(f"{prefix}{messages[idx].text}")
            trailing_addendum_items.append((messages[idx].role, messages[idx].text))
        idx -= 1
    if idx >= 0 and (messages[idx].role == "tool" or (messages[idx].role == "user" and messages[idx].tool_results)):
        while idx >= 0 and (
            messages[idx].role == "tool" or (messages[idx].role == "user" and messages[idx].tool_results)
        ):
            if messages[idx].images:
                trailing_addendum_has_images = True
            if messages[idx].text.strip():
                trailing_addendum_parts.append(messages[idx].text)
                trailing_addendum_items.append(("user", messages[idx].text))
            trailing_results.extend(reversed(messages[idx].tool_results))
            idx -= 1
        trailing_results.reverse()
        trailing_addendum_parts.reverse()
        trailing_addendum_items.reverse()
    else:
        trailing_addendum_parts = []
        trailing_addendum_items = []
        trailing_addendum_has_images = False
    return (
        tuple(trailing_results),
        "\n\n".join(trailing_addendum_parts).strip(),
        tuple(trailing_addendum_items),
        trailing_addendum_has_images,
    )


_RESPONSES_NON_MESSAGE_TYPES = frozenset(
    {
        "reasoning",
        "item_reference",
        "web_search_call",
        "file_search_call",
        "computer_call",
        "code_interpreter_call",
        "mcp_list_tools",
        "mcp_call",
        "mcp_approval_request",
        "mcp_approval_response",
    }
)


def _extract_strict_system_text(raw: Any, *, depth: int = 0, max_depth: int = 16) -> str:
    """Extract readable system text without coercing empty dicts, booleans, or numbers into truthy strings."""
    if depth > max_depth:
        raise ValueError("Content nesting exceeds maximum depth")
    if raw is None or isinstance(raw, (bool, int, float)):
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        chunks: List[str] = []
        for item in raw:
            t = _extract_strict_system_text(item, depth=depth + 1, max_depth=max_depth)
            if t:
                chunks.append(t)
        return "\n".join(chunks).strip()
    if isinstance(raw, dict):
        parts = raw.get("parts")
        if isinstance(parts, list):
            chunks = []
            for p in parts:
                t = _extract_strict_system_text(p, depth=depth + 1, max_depth=max_depth)
                if t:
                    chunks.append(t)
            return "\n".join(chunks).strip()
        extracted = _extract_text_from_block(raw, depth=depth + 1, max_depth=max_depth)
        return extracted.strip() if isinstance(extracted, str) else ""
    return ""


def _extract_top_level_system(body: Dict[str, Any]) -> List[str]:
    """Extract optional top-level system instructions across Anthropic/Responses/Gemini payload variants."""
    parts: List[str] = []
    for key in ("system", "instructions", "systemInstruction", "system_instruction"):
        raw = body.get(key)
        if raw is None:
            continue
        txt = _extract_strict_system_text(raw)
        if txt:
            parts.append(txt)
    return parts


def _normalize_fallback_content_parts(content: Any, *, protocol: str) -> Any:
    """Normalize Responses API `input_image` parts inside a content list so existing image validators run unchanged."""
    if not isinstance(content, list):
        return content
    out: List[Any] = []
    for part in content:
        if not isinstance(part, dict):
            out.append(part)
            continue
        ptype = str(part.get("type") or "").strip().lower()
        if ptype == "input_image":
            raw_url = part.get("image_url")
            url_str = raw_url.get("url") if isinstance(raw_url, dict) else (raw_url if isinstance(raw_url, str) else "")
            if protocol == "openai":
                out.append({"type": "image_url", "image_url": {"url": url_str}})
            else:
                # Match prefix/header first to avoid running regex over huge invalid/non-data strings unnecessarily.
                stripped_u = url_str.strip() if isinstance(url_str, str) else ""
                m = _DATA_URL_IMAGE_RE.match(stripped_u) if stripped_u.lower().startswith("data:image/") else None
                if m:
                    out.append(
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": m.group(1), "data": m.group(2)},
                        }
                    )
                else:
                    out.append({"type": "image", "source": {"type": "url", "url": url_str}})
            continue
        out.append(part)
    return out


def _normalize_fallback_messages(body: Dict[str, Any], *, protocol: str) -> List[Dict[str, Any]]:
    """Derive message list from Responses (`input`), legacy Completions (`prompt`), or Gemini (`contents`) when `messages` is absent/empty."""
    raw_input = body.get("input")
    if isinstance(raw_input, str):
        if raw_input.strip():
            return [{"role": "user", "content": raw_input}]
    elif isinstance(raw_input, list) and raw_input:
        derived: List[Dict[str, Any]] = []
        pending_fc_ids: collections.deque[str] = collections.deque()
        for item_idx, item in enumerate(raw_input):
            if isinstance(item, str):
                if item.strip():
                    derived.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").strip().lower()
            if itype in _RESPONSES_NON_MESSAGE_TYPES:
                continue
            if itype == "function_call":
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                cid = (str(item.get("call_id") or "").strip() or str(item.get("id") or "").strip() or f"call_{item_idx}")
                pending_fc_ids.append(cid)
                raw_args = item.get("arguments", "{}")
                if protocol == "openai":
                    tc_obj = {"id": cid, "type": "function", "function": {"name": name, "arguments": raw_args}}
                    if derived and derived[-1].get("role") == "assistant":
                        prev_tcs = derived[-1].get("tool_calls")
                        if isinstance(prev_tcs, list):
                            prev_tcs.append(tc_obj)
                        else:
                            derived[-1]["tool_calls"] = [tc_obj]
                    else:
                        derived.append({"role": "assistant", "content": "", "tool_calls": [tc_obj]})
                else:
                    parsed_args = _parse_tool_arguments(raw_args)
                    tu_block = {"type": "tool_use", "id": cid, "name": name, "input": parsed_args}
                    if derived and derived[-1].get("role") == "assistant" and isinstance(derived[-1].get("content"), list):
                        derived[-1]["content"].append(tu_block)
                    else:
                        derived.append({"role": "assistant", "content": [tu_block]})
                continue
            if itype == "function_call_output":
                cid = (
                    str(item.get("call_id") or "").strip()
                    or str(item.get("id") or "").strip()
                    or (pending_fc_ids.popleft() if pending_fc_ids else f"call_{item_idx}")
                )
                out_text = _flatten_content_to_text(item.get("output"))
                if protocol == "openai":
                    derived.append({"role": "tool", "tool_call_id": cid, "content": out_text})
                else:
                    tr_block = {"type": "tool_result", "tool_use_id": cid, "content": out_text}
                    if (
                        derived
                        and derived[-1].get("role") == "user"
                        and isinstance(derived[-1].get("content"), list)
                        and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in derived[-1]["content"])
                    ):
                        derived[-1]["content"].append(tr_block)
                    else:
                        derived.append({"role": "user", "content": [tr_block]})
                continue

            raw_role = str(item.get("role") or "").strip().lower()
            content = item.get("content")
            if content is None and isinstance(item.get("text"), str):
                content = item["text"]
            # Preserve hybrid OpenAI tool/assistant messages if passed inside `input`
            if raw_role == "tool" and item.get("tool_call_id") is not None:
                if protocol == "openai":
                    derived.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(item.get("tool_call_id") or "").strip(),
                            "content": _flatten_content_to_text(content),
                        }
                    )
                else:
                    derived.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": str(item.get("tool_call_id") or "").strip(),
                                    "content": _flatten_content_to_text(content),
                                }
                            ],
                        }
                    )
                continue
            if raw_role == "assistant" and isinstance(item.get("tool_calls"), list) and item["tool_calls"]:
                if protocol == "openai":
                    derived.append(dict(item))
                else:
                    blocks: List[Dict[str, Any]] = []
                    txt = _flatten_content_to_text(content)
                    if txt:
                        blocks.append({"type": "text", "text": txt})
                    for tc_i, rtc in enumerate(item["tool_calls"]):
                        if not isinstance(rtc, dict):
                            continue
                        fn = rtc.get("function") if isinstance(rtc.get("function"), dict) else {}
                        tname = str(fn.get("name") or rtc.get("name") or "").strip()
                        if tname:
                            tid = str(rtc.get("id") or f"call_{item_idx}_{tc_i}").strip()
                            blocks.append(
                                {
                                    "type": "tool_use",
                                    "id": tid,
                                    "name": tname,
                                    "input": _parse_tool_arguments(
                                        fn.get("arguments") if "arguments" in fn else rtc.get("arguments", "{}")
                                    ),
                                }
                            )
                    if blocks:
                        derived.append({"role": "assistant", "content": blocks})
                continue

            # Ignore degenerate/unknown dicts lacking both explicit message role+content and readable text/content
            if content is None:
                continue
            if isinstance(content, str) and not content.strip() and not raw_role:
                continue
            if isinstance(content, list) and not content and not raw_role:
                continue
            role = raw_role or "user"
            content = _normalize_fallback_content_parts(content, protocol=protocol)
            derived.append({"role": role, "content": content})
        if derived:
            return derived

    raw_prompt = body.get("prompt")
    if isinstance(raw_prompt, str):
        if raw_prompt.strip():
            return [{"role": "user", "content": raw_prompt}]
    elif isinstance(raw_prompt, list) and raw_prompt:
        str_parts = [p for p in raw_prompt if isinstance(p, str) and p.strip()]
        if str_parts:
            return [{"role": "user", "content": "\n".join(str_parts)}]

    raw_contents = body.get("contents")
    if isinstance(raw_contents, list) and raw_contents:
        derived = []
        for item in raw_contents:
            if isinstance(item, str):
                if item.strip():
                    derived.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            raw_role = str(item.get("role") or "user").strip().lower()
            role = "assistant" if raw_role == "model" else ("system" if raw_role == "system" else "user")
            parts = item.get("parts")
            if not isinstance(parts, list):
                txt = _flatten_content_to_text(item.get("content") or item.get("text"))
                if txt.strip():
                    derived.append({"role": role, "content": txt})
                continue
            converted: List[Dict[str, Any]] = []
            for p in parts:
                if isinstance(p, str):
                    converted.append({"type": "text", "text": p})
                    continue
                if not isinstance(p, dict):
                    continue
                if isinstance(p.get("text"), str):
                    converted.append({"type": "text", "text": p["text"]})
                    continue
                inline = p.get("inlineData") if isinstance(p.get("inlineData"), dict) else p.get("inline_data")
                if isinstance(inline, dict):
                    mt = str(inline.get("mimeType") or inline.get("mime_type") or "").strip()
                    b64 = inline.get("data")
                    if isinstance(b64, str):
                        if protocol == "openai":
                            compact_b64 = re.sub(r"\s+", "", b64) if len(b64) <= 20 * 1024 * 1024 else b64
                            converted.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{compact_b64}"}})
                        else:
                            converted.append(
                                {"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64}}
                            )
            if converted:
                derived.append({"role": role, "content": converted})
        if derived:
            return derived

    return []


def parse_openai_request(
    body: Dict[str, Any],
    *,
    default_model: str = "gemini-4-carbon",
    default_thought_level: str = "low",
    max_image_bytes: int = 10 * 1024 * 1024,
    max_total_image_bytes: int = 20 * 1024 * 1024,
    max_images: int = 16,
    history_keep_images: int = 4,
    max_schema_nodes: int = 2000,
    max_tools: int = 128,
) -> CanonicalRequest:
    """Normalize an OpenAI `/v1/chat/completions` JSON payload into CanonicalRequest."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")

    raw_messages = body.get("messages")
    if raw_messages is not None and not isinstance(raw_messages, list):
        raise ValueError("Field 'messages' must be a non-empty list")

    top_system_parts = _extract_top_level_system(body)
    if not raw_messages:
        raw_messages = _normalize_fallback_messages(body, protocol="openai")
        if not raw_messages and not top_system_parts:
            raise ValueError("Field 'messages' must be a non-empty list")

    explicit_effort = body.get("reasoning_effort")
    if not isinstance(explicit_effort, str):
        explicit_effort = None
    model_spec = parse_model_spec(
        str(body.get("model") or ""),
        default_model=default_model,
        default_thought_level=default_thought_level,
        explicit_effort=explicit_effort,
    )

    last_user_idx, kept_hist_image_coords = _select_kept_historical_image_coords(
        raw_messages,
        image_part_type="image_url",
        history_keep_images=history_keep_images,
        max_images=max_images,
    )

    system_parts: List[str] = list(top_system_parts)
    messages: List[CanonicalMessage] = []
    seen_non_system = False
    total_images = 0
    total_image_bytes = 0

    for msg_idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ValueError("Each message must be an object")
        role = str(msg.get("role") or "").strip().lower()
        if role in ("system", "developer"):
            txt = _flatten_content_to_text(msg.get("content"))
            if txt.strip():
                if not seen_non_system:
                    system_parts.append(txt.strip())
                else:
                    # Preserve mid-conversation / post-history system messages at their exact position!
                    messages.append(CanonicalMessage(role="system", text=txt))
            continue

        seen_non_system = True

        if role in ("tool", "function"):
            raw_tc_id = str(msg.get("tool_call_id") or "").strip()
            raw_fn_name = str(msg.get("name") or "").strip()
            call_id = raw_tc_id or (f"call_{raw_fn_name}" if role == "function" and raw_fn_name else raw_fn_name)
            if not call_id:
                raise ValueError("Tool message missing 'tool_call_id'")
            content_str = _flatten_content_to_text(msg.get("content"))
            messages.append(
                CanonicalMessage(
                    role="tool",
                    tool_results=(ToolResultItem(call_id=call_id, content=content_str),),
                )
            )
            continue

        if role == "assistant":
            text = _flatten_content_to_text(msg.get("content"))
            raw_tcs = msg.get("tool_calls")
            if raw_tcs is not None and not isinstance(raw_tcs, list):
                raise ValueError("Field 'tool_calls' on assistant message must be a list")
            tcs: List[ToolCallRecord] = []
            for raw_tc in raw_tcs or []:
                if not isinstance(raw_tc, dict):
                    continue
                fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else {}
                tc_id = str(raw_tc.get("id") or f"call_{msg_idx}_{len(tcs)}")
                tc_name = str(fn.get("name") or raw_tc.get("name") or "")
                raw_args_val = fn.get("arguments") if "arguments" in fn else raw_tc.get("arguments", "{}")
                parsed_args = _parse_tool_arguments(raw_args_val)
                if tc_name:
                    tcs.append(ToolCallRecord(call_id=tc_id, name=tc_name, arguments=parsed_args))
            # Support legacy OpenAI assistant `function_call` field
            raw_fc = msg.get("function_call")
            if isinstance(raw_fc, dict) and not tcs:
                fc_name = str(raw_fc.get("name") or "").strip()
                fc_args = _parse_tool_arguments(raw_fc.get("arguments", "{}"))
                if fc_name:
                    tcs.append(ToolCallRecord(call_id=f"call_{fc_name}", name=fc_name, arguments=fc_args))
            messages.append(CanonicalMessage(role="assistant", text=text, tool_calls=tuple(tcs)))
            continue

        if role == "user":
            content = msg.get("content")
            text_chunks: List[str] = []
            omitted_chunk_indices: set[int] = set()
            images: List[ImageBlock] = []
            image_digests: List[str] = []
            if isinstance(content, str):
                text_chunks.append(content)
            elif isinstance(content, list):
                for part_idx, part in enumerate(content):
                    if isinstance(part, str):
                        text_chunks.append(part)
                    elif isinstance(part, dict):
                        ptype = str(part.get("type") or "").strip().lower()
                        if ptype == "image_url":
                            if (
                                kept_hist_image_coords is not None
                                and msg_idx < last_user_idx
                                and (msg_idx, part_idx) not in kept_hist_image_coords
                            ):
                                omitted_chunk_indices.add(len(text_chunks))
                                text_chunks.append("[historical image omitted]")
                                image_digests.append(_extract_openai_image_digest(part))
                                continue
                            img_obj = part.get("image_url")
                            if isinstance(img_obj, dict):
                                url = img_obj.get("url")
                            elif isinstance(img_obj, str):
                                url = img_obj
                            else:
                                url = None
                            if not isinstance(url, str):
                                raise ValueError("Field 'image_url.url' must be a string")
                            match = _DATA_URL_IMAGE_RE.match(url.strip())
                            if not match:
                                raise ValueError(
                                    "Only inline base64 data:image/(png|jpeg|webp|gif);base64,... URLs are supported"
                                )
                            img_blk, decoded_len = _validate_base64_image(match.group(1), match.group(2), max_image_bytes)
                            total_images += 1
                            total_image_bytes += decoded_len
                            if total_images > max_images:
                                raise ValueError(f"Too many images in request ({total_images} > {max_images})")
                            if total_image_bytes > max_total_image_bytes:
                                raise ValueError(f"Total image payload exceeds {max_total_image_bytes} bytes")
                            images.append(img_blk)
                            image_digests.append(_compact_b64_digest(img_blk.data_b64))
                        else:
                            extracted = _extract_text_from_block(part)
                            if extracted is not None:
                                text_chunks.append(extracted)
            elif content is not None:
                text_chunks.append(str(content))
            messages.append(
                CanonicalMessage(
                    role="user",
                    text="\n".join(text_chunks),
                    images=tuple(images),
                    image_digests=tuple(image_digests),
                    hash_text=(
                        "\n".join(c for i, c in enumerate(text_chunks) if i not in omitted_chunk_indices)
                        if omitted_chunk_indices
                        else None
                    ),
                )
            )
            continue

        raise ValueError(f"Unsupported OpenAI message role: {role!r}")

    if not messages:
        if system_parts:
            messages.append(CanonicalMessage(role="user", text="请直接按照系统指令回应。"))
        else:
            raise ValueError("Request must contain at least one non-empty message")

    # Parse tools & legacy `functions` (deduplicating duplicate original tool names)
    mapper = ToolNameMapper(server_name="vt")
    tool_defs: List[ToolDef] = []
    seen_tool_names: set[str] = set()
    raw_tools = body.get("tools")
    if raw_tools is None and body.get("functions") is not None:
        raw_tools = body.get("functions")
    raw_tools = raw_tools or []
    if not isinstance(raw_tools, list):
        raise ValueError("Field 'tools' must be a list")
    if len(raw_tools) > max_tools:
        raise ValueError(f"Too many tools ({len(raw_tools)} > {max_tools})")

    tool_choice = body.get("tool_choice")
    if tool_choice is None and body.get("function_call") is not None:
        tool_choice = body.get("function_call")

    tool_choice_mode = "auto"
    tool_choice_name = ""
    if isinstance(tool_choice, str):
        tc_low = tool_choice.strip().lower()
        if tc_low == "none":
            tool_choice_mode = "none"
        elif tc_low in ("required", "any"):
            tool_choice_mode = "required"
    elif isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type") or "").strip().lower()
        if tc_type == "none":
            tool_choice_mode = "none"
        elif tc_type in ("required", "any"):
            tool_choice_mode = "required"
        else:
            fn_obj = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else tool_choice
            forced_name = str(fn_obj.get("name") or "").strip()
            if forced_name:
                tool_choice_mode = "tool"
                tool_choice_name = forced_name

    # Always parse all declared tools so overlong context-reference tool descriptions
    # remain available in `<tool_specifications>` even when `tool_choice` is `"none"` or narrows callable MCP tools.
    all_tool_defs: List[ToolDef] = []
    for rt in raw_tools:
        if not isinstance(rt, dict):
            continue
        fn = rt.get("function") if rt.get("type") == "function" and isinstance(rt.get("function"), dict) else rt
        orig_name = str(fn.get("name") or "").strip()
        if not orig_name or orig_name in seen_tool_names:
            continue
        seen_tool_names.add(orig_name)
        mcp_name = mapper.register(orig_name)
        desc = str(fn.get("description") or "")
        schema = sanitize_json_schema(
            fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {},
            max_nodes=max_schema_nodes,
        )
        all_tool_defs.append(
            ToolDef(
                original_name=orig_name,
                mcp_name=mcp_name,
                description=desc,
                input_schema=schema,
                oneshot=_extract_tool_oneshot_flag(rt, fn),
            )
        )

    if tool_choice_mode == "none":
        tool_defs = []
    elif tool_choice_mode == "tool" and tool_choice_name:
        matched_forced = [t for t in all_tool_defs if t.original_name == tool_choice_name]
        if matched_forced:
            tool_defs = matched_forced
        else:
            log.warning(
                "Forced tool_choice %r not found in declared tools (%d declared); falling back to tool_choice='auto'",
                tool_choice_name,
                len(all_tool_defs),
            )
            tool_defs = list(all_tool_defs)
            tool_choice_mode = "auto"
            tool_choice_name = ""
    else:
        tool_defs = list(all_tool_defs)

    # Parse OpenAI `response_format` (`json_object` / `json_schema`) into a clean system directive
    response_format_instruction = ""
    raw_rf = body.get("response_format")
    if isinstance(raw_rf, dict):
        rf_type = str(raw_rf.get("type") or "").strip().lower()
        if rf_type == "json_object":
            response_format_instruction = (
                "Output format requirement: Respond with a single valid JSON object only "
                "(no markdown code fences or surrounding prose)."
            )
        elif rf_type == "json_schema":
            js_obj = raw_rf.get("json_schema") if isinstance(raw_rf.get("json_schema"), dict) else {}
            js_name = str(js_obj.get("name") or "response").strip()[:80]
            js_schema = js_obj.get("schema") if isinstance(js_obj.get("schema"), dict) else None
            schema_txt = ""
            if js_schema is not None:
                try:
                    schema_txt = json.dumps(
                        sanitize_json_schema(js_schema, max_nodes=max_schema_nodes, force_root_object=False),
                        ensure_ascii=False,
                        allow_nan=False,
                    )[:8000]
                except Exception:
                    schema_txt = ""
            response_format_instruction = (
                f"Output format requirement: Respond with valid JSON strictly matching schema `{js_name}` only "
                "(no markdown code fences or surrounding prose)."
                + (f"\nSchema: {schema_txt}" if schema_txt else "")
            )

    # Collect trailing contiguous role="tool" messages (even if followed by trailing system/user addendum)
    # so suspended Virtual MCP sessions can resume cleanly without falling back to cold replay.
    trailing_results: List[ToolResultItem] = []
    trailing_addendum_parts: List[str] = []
    trailing_addendum_items: List[Tuple[str, str]] = []
    trailing_addendum_has_images = False
    idx = len(messages) - 1
    while idx >= 0 and messages[idx].role in ("user", "system"):
        if messages[idx].images:
            trailing_addendum_has_images = True
        if messages[idx].text.strip():
            prefix = "[System]: " if messages[idx].role == "system" else ""
            trailing_addendum_parts.append(f"{prefix}{messages[idx].text}")
            trailing_addendum_items.append((messages[idx].role, messages[idx].text))
        idx -= 1
    if idx >= 0 and messages[idx].role == "tool":
        while idx >= 0 and messages[idx].role == "tool":
            trailing_results.extend(reversed(messages[idx].tool_results))
            idx -= 1
        trailing_results.reverse()
        trailing_addendum_parts.reverse()
        trailing_addendum_items.reverse()
    else:
        trailing_addendum_parts = []
        trailing_addendum_items = []
        trailing_addendum_has_images = False

    raw_stream_opts = body.get("stream_options")
    if raw_stream_opts is not None and not isinstance(raw_stream_opts, dict):
        raise ValueError("'stream_options' must be an object")
    stream_opts = raw_stream_opts if isinstance(raw_stream_opts, dict) else {}
    raw_inc_usage = stream_opts.get("include_usage")
    if raw_inc_usage is not None and not isinstance(raw_inc_usage, bool):
        raise ValueError("'stream_options.include_usage' must be a boolean")
    parsed_inc_usage: Optional[bool] = raw_inc_usage if isinstance(raw_inc_usage, bool) else None
    return CanonicalRequest(
        protocol="openai",
        model_spec=model_spec,
        system_prompt="\n\n".join(system_parts),
        messages=tuple(messages),
        tools=tuple(tool_defs),
        tool_mapper=mapper,
        stream=bool(body.get("stream", False)),
        include_usage=parsed_inc_usage,
        trailing_tool_results=tuple(trailing_results),
        trailing_addendum_text="\n\n".join(trailing_addendum_parts),
        trailing_addendum_items=tuple(trailing_addendum_items),
        trailing_addendum_has_images=trailing_addendum_has_images,
        tools_fingerprint=_compute_tools_fingerprint(tool_defs, all_tools=all_tool_defs),
        tool_choice_mode=tool_choice_mode,
        tool_choice_name=tool_choice_name,
        response_format_instruction=response_format_instruction,
        all_tools=tuple(all_tool_defs),
    )


def parse_anthropic_request(
    body: Dict[str, Any],
    *,
    default_model: str = "gemini-4-carbon",
    default_thought_level: str = "low",
    max_image_bytes: int = 10 * 1024 * 1024,
    max_total_image_bytes: int = 20 * 1024 * 1024,
    max_images: int = 16,
    history_keep_images: int = 4,
    max_schema_nodes: int = 2000,
    max_tools: int = 128,
) -> CanonicalRequest:
    """Normalize an Anthropic `/v1/messages` JSON payload into CanonicalRequest."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")

    raw_messages = body.get("messages")
    if raw_messages is not None and not isinstance(raw_messages, list):
        raise ValueError("Field 'messages' must be a non-empty list")

    top_system_parts = _extract_top_level_system(body)
    if not raw_messages:
        raw_messages = _normalize_fallback_messages(body, protocol="anthropic")
        if not raw_messages and not top_system_parts:
            raise ValueError("Field 'messages' must be a non-empty list")

    explicit_effort = map_anthropic_thinking_to_effort(body.get("thinking"))
    model_spec = parse_model_spec(
        str(body.get("model") or ""),
        default_model=default_model,
        default_thought_level=default_thought_level,
        explicit_effort=explicit_effort,
    )

    last_user_idx, kept_hist_image_coords = _select_kept_historical_image_coords(
        raw_messages,
        image_part_type="image",
        history_keep_images=history_keep_images,
        max_images=max_images,
    )

    system_parts: List[str] = list(top_system_parts)
    messages: List[CanonicalMessage] = []
    seen_non_system = False
    total_images = 0
    total_image_bytes = 0

    for msg_idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ValueError("Each message must be an object")
        role = str(msg.get("role") or "").strip().lower()
        content = msg.get("content")

        if role in ("system", "developer"):
            txt = _flatten_content_to_text(content)
            if txt.strip():
                if not seen_non_system:
                    system_parts.append(txt.strip())
                else:
                    messages.append(CanonicalMessage(role="system", text=txt))
            continue

        seen_non_system = True

        if role == "assistant":
            text_parts: List[str] = []
            tcs: List[ToolCallRecord] = []
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, str):
                        text_parts.append(block)
                        continue
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "").strip().lower()
                    if btype == "tool_use":
                        tc_id = str(block.get("id") or f"toolu_{msg_idx}_{len(tcs)}")
                        tc_name = str(block.get("name") or "")
                        tc_input = _parse_tool_arguments(block.get("input"))
                        if tc_name:
                            tcs.append(ToolCallRecord(call_id=tc_id, name=tc_name, arguments=tc_input))
                    else:
                        extracted = _extract_text_from_block(block)
                        if extracted is not None:
                            text_parts.append(extracted)
            messages.append(CanonicalMessage(role="assistant", text="\n".join(text_parts), tool_calls=tuple(tcs)))
            continue

        if role == "user":
            text_parts = []
            omitted_part_indices: set[int] = set()
            images: List[ImageBlock] = []
            image_digests: List[str] = []
            tresults: List[ToolResultItem] = []
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for part_idx, block in enumerate(content):
                    if isinstance(block, str):
                        text_parts.append(block)
                    elif isinstance(block, dict):
                        btype = str(block.get("type") or "").strip().lower()
                        if btype == "image":
                            if (
                                kept_hist_image_coords is not None
                                and msg_idx < last_user_idx
                                and (msg_idx, part_idx) not in kept_hist_image_coords
                            ):
                                src_skip = block.get("source") if isinstance(block.get("source"), dict) else {}
                                image_digests.append(_compact_b64_digest(src_skip.get("data")))
                                omitted_part_indices.add(len(text_parts))
                                text_parts.append("[historical image omitted]")
                                continue
                            src = block.get("source") if isinstance(block.get("source"), dict) else {}
                            if str(src.get("type") or "").lower() != "base64":
                                raise ValueError("Only base64 Anthropic image blocks are supported")
                            raw_data = src.get("data")
                            if not isinstance(raw_data, str):
                                raise ValueError("Anthropic image source.data must be a string")
                            img_blk, decoded_len = _validate_base64_image(
                                str(src.get("media_type") or ""),
                                raw_data,
                                max_image_bytes,
                            )
                            total_images += 1
                            total_image_bytes += decoded_len
                            if total_images > max_images:
                                raise ValueError(f"Too many images in request ({total_images} > {max_images})")
                            if total_image_bytes > max_total_image_bytes:
                                raise ValueError(f"Total image payload exceeds {max_total_image_bytes} bytes")
                            images.append(img_blk)
                            image_digests.append(_compact_b64_digest(img_blk.data_b64))
                        elif btype == "tool_result":
                            tid = str(block.get("tool_use_id") or "").strip()
                            if not tid:
                                raise ValueError("Anthropic tool_result block missing 'tool_use_id'")
                            tresults.append(
                                ToolResultItem(
                                    call_id=tid,
                                    content=_flatten_content_to_text(block.get("content")),
                                    is_error=bool(block.get("is_error", False)),
                                )
                            )
                        else:
                            extracted = _extract_text_from_block(block)
                            if extracted is not None:
                                text_parts.append(extracted)
            has_meaningful_text = any(t.strip() for t in text_parts)
            if tresults and not has_meaningful_text and not images:
                messages.append(CanonicalMessage(role="tool", tool_results=tuple(tresults)))
            else:
                messages.append(
                    CanonicalMessage(
                        role="user",
                        text="\n".join(text_parts),
                        images=tuple(images),
                        tool_results=tuple(tresults),
                        image_digests=tuple(image_digests),
                        hash_text=(
                            "\n".join(c for i, c in enumerate(text_parts) if i not in omitted_part_indices)
                            if omitted_part_indices
                            else None
                        ),
                    )
                )
            continue

        raise ValueError(f"Unsupported Anthropic message role: {role!r}")

    system_prompt = "\n\n".join(system_parts)
    if not messages:
        if system_prompt:
            messages.append(CanonicalMessage(role="user", text="请直接按照系统指令回应。"))
        else:
            raise ValueError("Field 'messages' must be a non-empty list")

    mapper = ToolNameMapper(server_name="vt")
    tool_defs: List[ToolDef] = []
    seen_tool_names: set[str] = set()
    raw_tools = body.get("tools") or []
    if not isinstance(raw_tools, list):
        raise ValueError("Field 'tools' must be a list")
    if len(raw_tools) > max_tools:
        raise ValueError(f"Too many tools ({len(raw_tools)} > {max_tools})")

    tool_choice = body.get("tool_choice")
    tool_choice_mode = "auto"
    tool_choice_name = ""
    if isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type") or "").strip().lower()
        if tc_type == "none":
            tool_choice_mode = "none"
        elif tc_type == "any":
            tool_choice_mode = "required"
        elif tc_type == "tool":
            forced_name = str(tool_choice.get("name") or "").strip()
            if forced_name:
                tool_choice_mode = "tool"
                tool_choice_name = forced_name

    all_tool_defs: List[ToolDef] = []
    for rt in raw_tools:
        if not isinstance(rt, dict):
            continue
        orig_name = str(rt.get("name") or "").strip()
        if not orig_name or orig_name in seen_tool_names:
            continue
        seen_tool_names.add(orig_name)
        mcp_name = mapper.register(orig_name)
        desc = str(rt.get("description") or "")
        schema = sanitize_json_schema(
            rt.get("input_schema") if isinstance(rt.get("input_schema"), dict) else {},
            max_nodes=max_schema_nodes,
        )
        all_tool_defs.append(
            ToolDef(
                original_name=orig_name,
                mcp_name=mcp_name,
                description=desc,
                input_schema=schema,
                oneshot=_extract_tool_oneshot_flag(rt),
            )
        )

    if tool_choice_mode == "none":
        tool_defs = []
    elif tool_choice_mode == "tool" and tool_choice_name:
        matched_forced = [t for t in all_tool_defs if t.original_name == tool_choice_name]
        if matched_forced:
            tool_defs = matched_forced
        else:
            log.warning(
                "Forced tool_choice %r not found in declared tools (%d declared); falling back to tool_choice='auto'",
                tool_choice_name,
                len(all_tool_defs),
            )
            tool_defs = list(all_tool_defs)
            tool_choice_mode = "auto"
            tool_choice_name = ""
    else:
        tool_defs = list(all_tool_defs)

    trailing_results, trailing_addendum_text, trailing_addendum_items, trailing_addendum_has_images = _collect_trailing_tool_results(messages)

    return CanonicalRequest(
        protocol="anthropic",
        model_spec=model_spec,
        system_prompt=system_prompt,
        messages=tuple(messages),
        tools=tuple(tool_defs),
        tool_mapper=mapper,
        stream=bool(body.get("stream", False)),
        include_usage=True,
        trailing_tool_results=trailing_results,
        trailing_addendum_text=trailing_addendum_text,
        trailing_addendum_items=trailing_addendum_items,
        trailing_addendum_has_images=trailing_addendum_has_images,
        tools_fingerprint=_compute_tools_fingerprint(tool_defs, all_tools=all_tool_defs),
        tool_choice_mode=tool_choice_mode,
        tool_choice_name=tool_choice_name,
        all_tools=tuple(all_tool_defs),
    )


def _is_gemini_pure_function_response_msg(msg: Dict[str, Any]) -> bool:
    """Return True when a Gemini content entry carries only functionResponse parts (no images or user text)."""
    parts = msg.get("parts")
    if not isinstance(parts, list):
        return False
    has_fr = False
    for part in parts:
        if isinstance(part, str):
            if part.strip():
                return False
            continue
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("functionResponse"), dict) or isinstance(part.get("function_response"), dict):
            has_fr = True
        elif isinstance(part.get("inlineData"), dict) or isinstance(part.get("inline_data"), dict):
            return False
        elif isinstance(part.get("text"), str) and part["text"].strip():
            return False
    return has_fr


def _is_gemini_image_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    inline = part.get("inlineData") if isinstance(part.get("inlineData"), dict) else part.get("inline_data")
    if not isinstance(inline, dict):
        return False
    mt = str(inline.get("mimeType") or inline.get("mime_type") or "").split(";", 1)[0].strip().lower()
    if mt == "image/jpg":
        mt = "image/jpeg"
    return mt in _ALLOWED_IMAGE_MIMES


def _select_kept_historical_gemini_image_coords(
    raw_contents: Sequence[Any],
    *,
    history_keep_images: int,
    max_images: int,
) -> Tuple[int, Optional[Set[Tuple[int, int]]]]:
    """Compute `(last_user_idx, kept_hist_image_coords)` for Gemini multi-turn image sliding window."""
    last_user_idx = -1
    for idx in range(len(raw_contents) - 1, -1, -1):
        msg = raw_contents[idx]
        if isinstance(msg, str):
            last_user_idx = idx
            break
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role in ("user", "", "function", "tool"):
            if _is_gemini_pure_function_response_msg(msg):
                continue
            last_user_idx = idx
            break
    if history_keep_images < 0 or last_user_idx <= 0:
        return last_user_idx, None

    latest_img_count = 0
    latest_msg = raw_contents[last_user_idx]
    latest_parts = latest_msg.get("parts") if isinstance(latest_msg, dict) else None
    if isinstance(latest_parts, dict):
        latest_parts = [latest_parts]
    if isinstance(latest_parts, list):
        for part in latest_parts:
            if _is_gemini_image_part(part):
                latest_img_count += 1

    hist_coords: List[Tuple[int, int]] = []
    for m_idx in range(last_user_idx):
        msg = raw_contents[m_idx]
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role not in ("user", "", "function", "tool"):
            continue
        parts = msg.get("parts")
        if isinstance(parts, dict):
            parts = [parts]
        if not isinstance(parts, list):
            continue
        for p_idx, part in enumerate(parts):
            if _is_gemini_image_part(part):
                hist_coords.append((m_idx, p_idx))

    effective_keep = min(history_keep_images, max(0, max_images - latest_img_count))
    if effective_keep <= 0:
        return last_user_idx, set()
    return last_user_idx, set(hist_coords[-effective_keep:])


def parse_gemini_request(
    body: Dict[str, Any],
    *,
    model_id: str = "",
    stream: bool = False,
    default_model: str = "gemini-4-carbon",
    default_thought_level: str = "low",
    max_image_bytes: int = 10 * 1024 * 1024,
    max_total_image_bytes: int = 20 * 1024 * 1024,
    max_images: int = 16,
    history_keep_images: int = 4,
    max_schema_nodes: int = 2000,
    max_tools: int = 128,
) -> CanonicalRequest:
    """Normalize a native Google Gemini `generateContent` / `streamGenerateContent` JSON payload into CanonicalRequest."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")

    raw_model = (model_id or str(body.get("model") or "")).strip()
    if raw_model.lower().startswith("models/"):
        raw_model = raw_model[7:].strip()

    gen_cfg = body.get("generationConfig")
    if gen_cfg is None:
        gen_cfg = body.get("generation_config")
    if gen_cfg is not None and not isinstance(gen_cfg, dict):
        raise ValueError("Field 'generationConfig' must be an object")

    explicit_effort = map_gemini_thinking_to_effort(gen_cfg)
    model_spec = parse_model_spec(
        raw_model,
        default_model=default_model,
        default_thought_level=default_thought_level,
        explicit_effort=explicit_effort,
    )

    top_system_parts = _extract_top_level_system(body)

    raw_contents = body.get("contents")
    if isinstance(raw_contents, dict):
        raw_contents = [raw_contents]
    elif isinstance(raw_contents, str):
        raw_contents = [{"role": "user", "parts": [{"text": raw_contents}]}] if raw_contents.strip() else []
    elif raw_contents is not None and not isinstance(raw_contents, list):
        raise ValueError("Field 'contents' must be a non-empty list")

    if not raw_contents:
        # Allow OpenAI/Responses/prompt fallback if a hybrid client hits the Gemini endpoint
        fb_msgs = body.get("messages") if isinstance(body.get("messages"), list) and body.get("messages") else []
        if not fb_msgs:
            fb_msgs = _normalize_fallback_messages(body, protocol="openai")
        if fb_msgs:
            raw_contents = []
            for m in fb_msgs:
                if not isinstance(m, dict):
                    continue
                r = str(m.get("role") or "user").strip().lower()
                g_role = "model" if r == "assistant" else ("system" if r in ("system", "developer") else "user")
                txt = _flatten_content_to_text(m.get("content"))
                raw_contents.append({"role": g_role, "parts": [{"text": txt}]})
        elif not top_system_parts:
            raise ValueError("Field 'contents' must be a non-empty list")
        else:
            raw_contents = []

    last_user_idx, kept_hist_image_coords = _select_kept_historical_gemini_image_coords(
        raw_contents,
        history_keep_images=history_keep_images,
        max_images=max_images,
    )

    system_parts: List[str] = list(top_system_parts)
    messages: List[CanonicalMessage] = []
    seen_non_system = False
    total_images = 0
    total_image_bytes = 0
    pending_fc_ids_by_name: Dict[str, collections.deque[str]] = collections.defaultdict(collections.deque)

    for msg_idx, msg in enumerate(raw_contents):
        if isinstance(msg, str):
            seen_non_system = True
            messages.append(CanonicalMessage(role="user", text=msg))
            continue
        if not isinstance(msg, dict):
            raise ValueError("Each content entry must be an object")

        role = str(msg.get("role") or "user").strip().lower()
        parts = msg.get("parts")
        if parts is None:
            fallback_txt = _flatten_content_to_text(msg.get("text") if "text" in msg else msg.get("content"))
            parts = [{"text": fallback_txt}] if fallback_txt else []
        elif isinstance(parts, dict):
            parts = [parts]
        elif isinstance(parts, str):
            parts = [{"text": parts}]
        elif not isinstance(parts, list):
            raise ValueError("Field 'parts' must be a list")

        if role in ("system", "developer"):
            sys_chunks: List[str] = []
            for part in parts:
                if isinstance(part, str) and part.strip():
                    sys_chunks.append(part.strip())
                elif isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                    sys_chunks.append(part["text"].strip())
            txt = "\n".join(sys_chunks).strip()
            if txt:
                if not seen_non_system:
                    system_parts.append(txt)
                else:
                    messages.append(CanonicalMessage(role="system", text=txt))
            continue

        seen_non_system = True

        if role in ("model", "assistant"):
            text_parts: List[str] = []
            tcs: List[ToolCallRecord] = []
            for part in parts:
                if isinstance(part, str):
                    text_parts.append(part)
                    continue
                if not isinstance(part, dict):
                    continue
                if part.get("thought") is True:
                    # Skip historical model thinking parts (matching Anthropic thinking block handling)
                    continue
                fc = part.get("functionCall") if isinstance(part.get("functionCall"), dict) else part.get("function_call")
                if isinstance(fc, dict):
                    tc_name = str(fc.get("name") or "").strip()
                    if tc_name:
                        tc_id = str(fc.get("id") or "").strip() or f"call_{msg_idx}_{len(tcs)}"
                        tc_args = _parse_tool_arguments(fc.get("args"))
                        tcs.append(ToolCallRecord(call_id=tc_id, name=tc_name, arguments=tc_args))
                        pending_fc_ids_by_name[tc_name].append(tc_id)
                    continue
                if isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
            messages.append(CanonicalMessage(role="assistant", text="\n".join(text_parts), tool_calls=tuple(tcs)))
            continue

        if role in ("user", "function", "tool"):
            text_parts = []
            omitted_part_indices: set[int] = set()
            images: List[ImageBlock] = []
            image_digests: List[str] = []
            tresults: List[ToolResultItem] = []
            for part_idx, part in enumerate(parts):
                if isinstance(part, str):
                    text_parts.append(part)
                    continue
                if not isinstance(part, dict):
                    continue
                fr = (
                    part.get("functionResponse")
                    if isinstance(part.get("functionResponse"), dict)
                    else part.get("function_response")
                )
                if isinstance(fr, dict):
                    fr_name = str(fr.get("name") or "").strip()
                    fr_id = str(fr.get("id") or "").strip()
                    q = pending_fc_ids_by_name.get(fr_name)
                    if fr_id:
                        if q:
                            try:
                                q.remove(fr_id)
                            except ValueError:
                                pass
                    else:
                        if q:
                            fr_id = q.popleft()
                        else:
                            fr_id = f"call_{fr_name}" if fr_name else f"call_{msg_idx}_{part_idx}"
                    resp_obj = fr.get("response")
                    if isinstance(resp_obj, str):
                        resp_str = resp_obj
                    elif resp_obj is None:
                        resp_str = ""
                    else:
                        _check_json_depth(resp_obj)
                        resp_str = json.dumps(resp_obj, ensure_ascii=False, allow_nan=False)
                    tresults.append(ToolResultItem(call_id=fr_id, content=resp_str))
                    continue

                inline = part.get("inlineData") if isinstance(part.get("inlineData"), dict) else part.get("inline_data")
                if isinstance(inline, dict):
                    mt = str(inline.get("mimeType") or inline.get("mime_type") or "").strip().lower()
                    raw_b64 = inline.get("data")
                    if not isinstance(raw_b64, str):
                        raise ValueError("Gemini inlineData.data must be a string")
                    base_mt = mt.split(";", 1)[0].strip()
                    if base_mt.startswith("text/") or base_mt in ("application/json", "application/xml"):
                        if len(raw_b64) > (_MAX_TEXT_DOC_BYTES * 4) // 3 + 65536:
                            raise ValueError(f"Text inlineData exceeds {_MAX_TEXT_DOC_BYTES} bytes")
                        compact_txt = re.sub(r"\s+", "", raw_b64)
                        if not compact_txt:
                            continue
                        try:
                            decoded_txt = base64.b64decode(compact_txt, validate=True)
                        except Exception as exc:
                            raise ValueError(f"Invalid base64 text payload in inlineData: {exc}") from exc
                        if len(decoded_txt) > _MAX_TEXT_DOC_BYTES:
                            raise ValueError(f"Text inlineData exceeds {_MAX_TEXT_DOC_BYTES} bytes")
                        text_parts.append(decoded_txt.decode("utf-8", errors="replace"))
                        continue
                    norm_img_mt = "image/jpeg" if base_mt == "image/jpg" else base_mt
                    if (
                        norm_img_mt in _ALLOWED_IMAGE_MIMES
                        and kept_hist_image_coords is not None
                        and msg_idx < last_user_idx
                        and (msg_idx, part_idx) not in kept_hist_image_coords
                    ):
                        image_digests.append(_compact_b64_digest(raw_b64))
                        omitted_part_indices.add(len(text_parts))
                        text_parts.append("[historical image omitted]")
                        continue
                    img_blk, decoded_len = _validate_base64_image(base_mt, raw_b64, max_image_bytes)
                    total_images += 1
                    total_image_bytes += decoded_len
                    if total_images > max_images:
                        raise ValueError(f"Too many images in request ({total_images} > {max_images})")
                    if total_image_bytes > max_total_image_bytes:
                        raise ValueError(f"Total image payload exceeds {max_total_image_bytes} bytes")
                    images.append(img_blk)
                    image_digests.append(_compact_b64_digest(img_blk.data_b64))
                    continue

                if isinstance(part.get("fileData"), dict) or isinstance(part.get("file_data"), dict):
                    raise ValueError("Only inline base64 inlineData images are supported (fileData URI is not supported)")

                if isinstance(part.get("text"), str):
                    text_parts.append(part["text"])

            has_meaningful_text = any(t.strip() for t in text_parts)
            if tresults and not has_meaningful_text and not images:
                messages.append(CanonicalMessage(role="tool", tool_results=tuple(tresults)))
            else:
                messages.append(
                    CanonicalMessage(
                        role="user",
                        text="\n".join(text_parts),
                        images=tuple(images),
                        tool_results=tuple(tresults),
                        image_digests=tuple(image_digests),
                        hash_text=(
                            "\n".join(c for i, c in enumerate(text_parts) if i not in omitted_part_indices)
                            if omitted_part_indices
                            else None
                        ),
                    )
                )
            continue

        raise ValueError(f"Unsupported Gemini content role: {role!r}")

    system_prompt = "\n\n".join(system_parts)
    if not messages:
        if system_prompt:
            messages.append(CanonicalMessage(role="user", text="请直接按照系统指令回应。"))
        else:
            raise ValueError("Field 'contents' must be a non-empty list")

    # Parse Gemini `tools` (`functionDeclarations`) and `toolConfig.functionCallingConfig`
    mapper = ToolNameMapper(server_name="vt")
    all_tool_defs: List[ToolDef] = []
    seen_tool_names: set[str] = set()
    raw_tools = body.get("tools")
    if raw_tools is None:
        raw_tools = []
    elif isinstance(raw_tools, dict):
        raw_tools = [raw_tools]
    elif not isinstance(raw_tools, list):
        raise ValueError("Field 'tools' must be a list")

    for tool_entry in raw_tools:
        if not isinstance(tool_entry, dict):
            continue
        decls = tool_entry.get("functionDeclarations")
        if decls is None:
            decls = tool_entry.get("function_declarations")
        if not isinstance(decls, list):
            continue
        for decl in decls:
            if not isinstance(decl, dict):
                continue
            orig_name = str(decl.get("name") or "").strip()
            if not orig_name or orig_name in seen_tool_names:
                continue
            if len(all_tool_defs) >= max_tools:
                raise ValueError(f"Too many tools (>{max_tools})")
            seen_tool_names.add(orig_name)
            mcp_name = mapper.register(orig_name)
            desc = str(decl.get("description") or "")
            raw_schema = (
                decl.get("parametersJsonSchema")
                or decl.get("parameters_json_schema")
                or decl.get("parameters")
            )
            schema = sanitize_json_schema(
                raw_schema if isinstance(raw_schema, dict) else {},
                max_nodes=max_schema_nodes,
            )
            all_tool_defs.append(
                ToolDef(
                    original_name=orig_name,
                    mcp_name=mcp_name,
                    description=desc,
                    input_schema=schema,
                    oneshot=_extract_tool_oneshot_flag(decl, tool_entry),
                )
            )

    tool_choice_mode = "auto"
    tool_choice_name = ""
    allowed_names: Optional[Set[str]] = None
    raw_tcfg = body.get("toolConfig") if isinstance(body.get("toolConfig"), dict) else body.get("tool_config")
    if isinstance(raw_tcfg, dict):
        fcc = (
            raw_tcfg.get("functionCallingConfig")
            if isinstance(raw_tcfg.get("functionCallingConfig"), dict)
            else raw_tcfg.get("function_calling_config")
        )
        if isinstance(fcc, dict):
            mode_u = str(fcc.get("mode") or "AUTO").strip().upper()
            raw_allowed = (
                fcc.get("allowedFunctionNames")
                if isinstance(fcc.get("allowedFunctionNames"), list)
                else fcc.get("allowed_function_names")
            )
            if isinstance(raw_allowed, list):
                allowed_list = [str(x).strip() for x in raw_allowed if isinstance(x, str) and x.strip()]
                if allowed_list:
                    allowed_names = set(allowed_list)
            if mode_u == "NONE":
                tool_choice_mode = "none"
            elif mode_u == "ANY":
                if allowed_names and len(allowed_names) == 1:
                    tool_choice_mode = "tool"
                    tool_choice_name = next(iter(allowed_names))
                else:
                    tool_choice_mode = "required"
            else:
                tool_choice_mode = "auto"

    if tool_choice_mode == "none":
        tool_defs: List[ToolDef] = []
    elif tool_choice_mode == "tool":
        matched = [t for t in all_tool_defs if t.original_name == tool_choice_name]
        if matched:
            tool_defs = matched
        else:
            tool_defs = list(all_tool_defs)
            tool_choice_mode = "auto"
            tool_choice_name = ""
    elif allowed_names:
        filtered = [t for t in all_tool_defs if t.original_name in allowed_names]
        tool_defs = filtered if filtered else list(all_tool_defs)
    else:
        tool_defs = list(all_tool_defs)

    # Parse Gemini structured output (`generationConfig.responseMimeType` + `responseSchema`/`responseJsonSchema`)
    response_format_instruction = ""
    if isinstance(gen_cfg, dict):
        resp_mime = str(gen_cfg.get("responseMimeType") or gen_cfg.get("response_mime_type") or "").strip().lower()
        raw_rschema = (
            gen_cfg.get("responseJsonSchema")
            or gen_cfg.get("response_json_schema")
            or gen_cfg.get("responseSchema")
            or gen_cfg.get("response_schema")
        )
        if resp_mime == "application/json" or isinstance(raw_rschema, dict):
            schema_txt = ""
            if isinstance(raw_rschema, dict):
                try:
                    schema_txt = json.dumps(
                        sanitize_json_schema(raw_rschema, max_nodes=max_schema_nodes, force_root_object=False),
                        ensure_ascii=False,
                        allow_nan=False,
                    )[:8000]
                except Exception:
                    schema_txt = ""
            if schema_txt:
                response_format_instruction = (
                    "Output format requirement: Respond with valid JSON strictly matching the schema below only "
                    "(no markdown code fences or surrounding prose).\n"
                    f"Schema: {schema_txt}"
                )
            else:
                response_format_instruction = (
                    "Output format requirement: Respond with a single valid JSON object only "
                    "(no markdown code fences or surrounding prose)."
                )

    trailing_results, trailing_addendum_text, trailing_addendum_items, trailing_addendum_has_images = _collect_trailing_tool_results(messages)

    return CanonicalRequest(
        protocol="gemini",
        model_spec=model_spec,
        system_prompt=system_prompt,
        messages=tuple(messages),
        tools=tuple(tool_defs),
        tool_mapper=mapper,
        stream=bool(stream),
        include_usage=True,
        trailing_tool_results=trailing_results,
        trailing_addendum_text=trailing_addendum_text,
        trailing_addendum_items=trailing_addendum_items,
        trailing_addendum_has_images=trailing_addendum_has_images,
        tools_fingerprint=_compute_tools_fingerprint(tool_defs, all_tools=all_tool_defs),
        tool_choice_mode=tool_choice_mode,
        tool_choice_name=tool_choice_name,
        response_format_instruction=response_format_instruction,
        all_tools=tuple(all_tool_defs),
    )


def _format_tool_result_line(
    tr: ToolResultItem,
    *,
    text_transform: Optional[Callable[[str], str]] = None,
    max_chars: int = 0,
) -> str:
    safe_id = _sanitize_header_token(tr.call_id)
    err_tag = " error=true" if tr.is_error else ""
    content = tr.content
    if max_chars > 0 and content and len(content) > max_chars:
        omitted = len(content) - max_chars
        content = f"{content[:max_chars]}...[truncated {omitted} chars]"
    body = text_transform(content) if (text_transform and content) else content
    body = _neutralize_gateway_frame_delimiters(body)
    return f"[ToolResult id={safe_id}{err_tag}]: {body}"


def _format_tool_call_line(tc: ToolCallRecord) -> str:
    safe_id = _sanitize_header_token(tc.call_id)
    safe_name = _sanitize_header_token(tc.name)
    args_json = _neutralize_gateway_frame_delimiters(
        json.dumps(tc.arguments, ensure_ascii=False),
        escape_role_lines=False,
    )
    return f"[AssistantToolCall (already executed) id={safe_id} name={safe_name}]: {args_json}"


_ALREADY_EXECUTED_TOOL_NOTE = (
    "The tool call(s) shown above have ALREADY been executed and their results are provided above. "
    "Do NOT invoke the same tool(s) with the same arguments again; use the provided results directly to continue."
)


# Empirical agy acp 1.5.21 limits:
# - USER_INPUT (`session/prompt` text block) is hard-truncated by agy at ~192 KB UTF-8.
# - MCP `tools/call` output is hard-truncated by agy at ~4.7 KB chars (writing overflow to output.txt,
#   which minimal-gateway cannot read because tools=[] disables read_file).
# - `_meta.antigravity.systemPrompt.append` carries 900+ KB UTF-8 verbatim without truncation.
USER_PROMPT_OFFLOAD_BYTES = 4_000
USER_TAIL_OFFLOAD_BYTES = 100_000
USER_TOOL_TAIL_OFFLOAD_BYTES = 32_000
MCP_INLINE_TOOL_RESULT_MAX_CHARS = 3500
MCP_INLINE_TOOL_RESULT_MAX_BYTES = 8000

_OFFLOADED_TAIL_TRIGGER = (
    "请读取系统上下文中 <conversation_history> 与 <current_turn_context> 的完整内容，"
    "并直接回应最新一轮用户输入。"
)


def _split_messages_for_fresh_turn(
    messages: Sequence[CanonicalMessage],
) -> Tuple[Sequence[CanonicalMessage], Sequence[CanonicalMessage]]:
    if not messages:
        return (), ()
    if len(messages) == 1:
        return (), (messages[0],)
    if messages[-1].role == "tool":
        split_idx = len(messages) - 1
        while split_idx > 0 and messages[split_idx - 1].role == "tool":
            split_idx -= 1
        return messages[:split_idx], messages[split_idx:]
    return messages[:-1], (messages[-1],)


def _compute_history_verbatim_tool_indices(
    history_msgs: Sequence[CanonicalMessage],
    *,
    keep_recent: int = 2,
) -> Set[int]:
    """Return indices of the most recent `keep_recent` historical messages containing tool results."""
    if keep_recent <= 0:
        return set()
    tool_indices = [i for i, m in enumerate(history_msgs) if m.tool_results]
    return set(tool_indices[-keep_recent:])


def _format_history_message_lines(
    msg: CanonicalMessage,
    *,
    text_transform: Optional[Callable[[str], str]] = None,
    max_tool_result_chars: int = 0,
) -> List[str]:
    """Single source of truth for serializing one historical message inside `<conversation_history>`."""
    _tx = (lambda s: text_transform(s) if (text_transform and s) else s)
    lines: List[str] = []
    if msg.role == "system":
        if msg.text:
            lines.append(f"[System]: {_neutralize_gateway_frame_delimiters(_tx(msg.text))}")
    elif msg.role == "user":
        for tr in msg.tool_results:
            lines.append(
                _format_tool_result_line(tr, text_transform=text_transform, max_chars=max_tool_result_chars)
            )
        if msg.text:
            lines.append(f"[User]: {_neutralize_gateway_frame_delimiters(_tx(msg.text))}")
    elif msg.role == "assistant":
        if msg.text:
            lines.append(f"[Assistant]: {_neutralize_gateway_frame_delimiters(_tx(msg.text))}")
        for tc in msg.tool_calls:
            lines.append(_format_tool_call_line(tc))
    elif msg.role == "tool":
        for tr in msg.tool_results:
            lines.append(
                _format_tool_result_line(tr, text_transform=text_transform, max_chars=max_tool_result_chars)
            )
    return lines


def _render_pure_text_history(
    history_msgs: Sequence[CanonicalMessage],
    *,
    text_transform: Optional[Callable[[str], str]] = None,
    history_tool_result_max_chars: int = 0,
) -> str:
    if not history_msgs:
        return ""
    verbatim_tool_indices = (
        _compute_history_verbatim_tool_indices(history_msgs, keep_recent=2)
        if history_tool_result_max_chars > 0
        else set()
    )
    lines: List[str] = ["<conversation_history>"]
    for idx, msg in enumerate(history_msgs):
        per_msg_limit = (
            0
            if (history_tool_result_max_chars <= 0 or idx in verbatim_tool_indices)
            else history_tool_result_max_chars
        )
        lines.extend(
            _format_history_message_lines(
                msg,
                text_transform=text_transform,
                max_tool_result_chars=per_msg_limit,
            )
        )
    lines.append("</conversation_history>")
    return "\n".join(lines)


def _render_pure_text_tail(
    req: CanonicalRequest,
    tail_msgs: Sequence[CanonicalMessage],
    *,
    text_transform: Optional[Callable[[str], str]] = None,
) -> str:
    if not tail_msgs:
        return ""
    _tx = (lambda s: text_transform(s) if (text_transform and s) else s)
    lines: List[str] = []
    if all(m.role == "tool" for m in tail_msgs):
        for m in tail_msgs:
            for tr in m.tool_results:
                lines.append(_format_tool_result_line(tr, text_transform=text_transform))
        lines.append(_ALREADY_EXECUTED_TOOL_NOTE)
        return "\n".join(lines)
    last = tail_msgs[-1]
    if last.role == "user":
        if last.tool_results:
            for tr in last.tool_results:
                lines.append(_format_tool_result_line(tr, text_transform=text_transform))
        if last.tool_results or req.trailing_tool_results:
            lines.append(_ALREADY_EXECUTED_TOOL_NOTE)
        if last.text:
            lines.append(_neutralize_gateway_frame_delimiters(_tx(last.text)))
    elif last.role == "system":
        if last.text:
            lines.append(f"[System]: {_neutralize_gateway_frame_delimiters(_tx(last.text))}")
        if req.trailing_tool_results:
            lines.append(_ALREADY_EXECUTED_TOOL_NOTE)
    else:
        if last.tool_calls:
            if last.text:
                lines.append(_neutralize_gateway_frame_delimiters(_tx(last.text)))
            for tc in last.tool_calls:
                lines.append(_format_tool_call_line(tc))
        elif last.text:
            lines.append(
                "[Assistant prefill — continue seamlessly from the exact text below without repeating it]:\n"
                + _neutralize_gateway_frame_delimiters(_tx(last.text))
            )
        else:
            lines.append("Continue the assistant response naturally.")
    return "\n".join(lines)


def _compute_fresh_offload_plan(
    req: CanonicalRequest,
    *,
    text_transform: Optional[Callable[[str], str]] = None,
    history_tool_result_max_chars: int = 0,
) -> Tuple[str, str, bool, bool]:
    """Decide whether to offload history and/or tail text into `_meta.antigravity.systemPrompt.append`."""
    history_msgs, tail_msgs = _split_messages_for_fresh_turn(req.messages)
    history_has_images = any(bool(m.images) for m in history_msgs)
    history_has_tools = any(bool(m.tool_calls) or bool(m.tool_results) for m in history_msgs)
    tail_has_images = any(bool(m.images) for m in tail_msgs)
    tail_has_tools = any(m.role == "tool" or bool(m.tool_results) for m in tail_msgs) or bool(req.trailing_tool_results)

    history_text = (
        _render_pure_text_history(
            history_msgs,
            text_transform=text_transform,
            history_tool_result_max_chars=history_tool_result_max_chars,
        )
        if not history_has_images
        else ""
    )
    tail_text = _render_pure_text_tail(req, tail_msgs, text_transform=text_transform) if not tail_has_images else ""

    # UTF-8 byte length is always >= Unicode code-point count; short-circuit before materializing temporary bytes.
    tail_limit = USER_TOOL_TAIL_OFFLOAD_BYTES if tail_has_tools else USER_TAIL_OFFLOAD_BYTES
    if not tail_text or tail_has_images:
        offload_tail = False
        tail_bytes = 0
    elif len(tail_text) > tail_limit:
        offload_tail = True
        tail_bytes = len(tail_text)
    else:
        tail_bytes = len(tail_text.encode("utf-8"))
        offload_tail = tail_bytes > tail_limit

    if not history_text or history_has_images:
        offload_history = False
    elif history_has_tools or (len(history_text) + tail_bytes) > USER_PROMPT_OFFLOAD_BYTES:
        offload_history = True
    else:
        hist_bytes = len(history_text.encode("utf-8"))
        offload_history = (hist_bytes + tail_bytes) > USER_PROMPT_OFFLOAD_BYTES
    return history_text, tail_text, offload_history, offload_tail


def _render_tool_choice_directive(req: CanonicalRequest) -> str:
    if req.tool_choice_mode == "tool" and req.tool_choice_name:
        return (
            f"Tool choice requirement: You MUST invoke the tool `{req.tool_choice_name}` "
            "to complete this turn. Do not answer with plain text alone."
        )
    if req.tool_choice_mode == "required" and req.tools:
        return "Tool choice requirement: You MUST invoke at least one of the declared tools in this turn."
    return ""


def build_system_prompt_append(
    req: CanonicalRequest,
    *,
    text_transform: Optional[Callable[[str], str]] = None,
    offload_large_context: bool = False,
    offload_flags_out: Optional[List[bool]] = None,
    history_tool_result_max_chars: int = 0,
) -> str:
    """Assemble the complete systemInstruction payload for ACP `systemPrompt` / `_meta.antigravity.systemPrompt.append`.

    Routes leading system instructions, overlong tool specifications, multi-turn/prefilled-tool
    conversation history (avoiding agy's ~192 KB USER_INPUT cap), and tool_choice / response_format directives
    into the real `systemInstruction` track.
    """
    sections: List[str] = []
    if req.system_prompt:
        sections.append(text_transform(req.system_prompt) if text_transform else req.system_prompt)
    overflow_specs = build_overflow_tool_specifications(req.all_tools or req.tools, text_transform=text_transform)
    if overflow_specs:
        sections.append(overflow_specs)
    offload_history = False
    offload_tail = False
    if offload_large_context:
        history_text, tail_text, offload_history, offload_tail = _compute_fresh_offload_plan(
            req,
            text_transform=text_transform,
            history_tool_result_max_chars=history_tool_result_max_chars,
        )
        if offload_history and history_text:
            sections.append(history_text)
        if offload_tail and tail_text:
            sections.append(f"<current_turn_context>\n{tail_text}\n</current_turn_context>")
    if offload_flags_out is not None:
        offload_flags_out[:] = [offload_history, offload_tail]
    tc_dir = _render_tool_choice_directive(req)
    if tc_dir:
        sections.append(tc_dir)
    if req.response_format_instruction:
        sections.append(req.response_format_instruction)
    return "\n\n".join(sections)


def build_acp_prompt_blocks(
    req: CanonicalRequest,
    *,
    incremental_only: bool = False,
    embed_system_in_prompt: bool = True,
    text_transform: Optional[Callable[[str], str]] = None,
    offload_large_context: bool = False,
    precomputed_offload: Optional[Tuple[bool, bool]] = None,
    history_tool_result_max_chars: int = 0,
) -> List[Dict[str, Any]]:
    """Build ACP `session/prompt` content blocks for either an incremental user turn or full history replay."""
    blocks: List[Dict[str, Any]] = []
    _tx = (lambda s: text_transform(s) if (text_transform and s) else s)

    if incremental_only and req.messages and req.messages[-1].role == "user" and not req.messages[-1].tool_results:
        last = req.messages[-1]
        if last.text:
            blocks.append({"type": "text", "text": _tx(last.text)})
        for img in last.images:
            blocks.append({"type": "image", "data": img.data_b64, "mimeType": img.mime_type})
        return blocks or [{"type": "text", "text": ""}]

    offload_history = False
    offload_tail = False
    if not embed_system_in_prompt and offload_large_context:
        if precomputed_offload is not None:
            offload_history, offload_tail = precomputed_offload
        else:
            _, _, offload_history, offload_tail = _compute_fresh_offload_plan(
                req,
                text_transform=text_transform,
                history_tool_result_max_chars=history_tool_result_max_chars,
            )

    # Fresh session: in `meta_append` mode (`embed_system_in_prompt=False`), system prompt,
    # `<tool_specifications>`, and oversized history/tool dumps live in `systemInstruction`,
    # keeping USER_INPUT small and untruncated.
    prefix_sections: List[str] = []
    if embed_system_in_prompt:
        if req.system_prompt:
            safe_sys = _neutralize_gateway_frame_delimiters(_tx(req.system_prompt), escape_role_lines=False)
            prefix_sections.append(f"<system_instructions>\n{safe_sys}\n</system_instructions>")
        overflow_tool_specs = build_overflow_tool_specifications(req.all_tools or req.tools, text_transform=text_transform)
        if overflow_tool_specs:
            prefix_sections.append(overflow_tool_specs)
        tc_dir = _render_tool_choice_directive(req)
        if tc_dir:
            prefix_sections.append(tc_dir)
        if req.response_format_instruction:
            prefix_sections.append(req.response_format_instruction)

    if len(req.messages) == 1 and req.messages[0].role == "user" and not req.messages[0].tool_results:
        msg = req.messages[0]
        if offload_tail and not msg.images:
            return [{"type": "text", "text": _OFFLOADED_TAIL_TRIGGER}]
        user_text = _tx(msg.text) if msg.text else ""
        if prefix_sections and user_text:
            user_text = _neutralize_gateway_frame_delimiters(user_text, escape_role_lines=False)
        combined_text = "\n\n".join(prefix_sections + ([user_text] if user_text else []))
        if combined_text:
            blocks.append({"type": "text", "text": combined_text})
        for img in msg.images:
            blocks.append({"type": "image", "data": img.data_b64, "mimeType": img.mime_type})
        return blocks or [{"type": "text", "text": ""}]

    # Split into prior conversation history and the current trailing turn.
    # Group contiguous trailing role="tool" messages together so parallel tool results aren't split.
    history_msgs, tail_msgs = _split_messages_for_fresh_turn(req.messages)

    text_buf: List[str] = []

    def _flush_text() -> None:
        nonlocal text_buf
        joined = "\n".join(text_buf)
        if joined:
            blocks.append({"type": "text", "text": joined})
        text_buf = []

    if prefix_sections:
        text_buf.append("\n\n".join(prefix_sections))
        text_buf.append("")

    if history_msgs and not offload_history:
        verbatim_tool_indices = (
            _compute_history_verbatim_tool_indices(history_msgs, keep_recent=2)
            if history_tool_result_max_chars > 0
            else set()
        )
        text_buf.append("<conversation_history>")
        for idx, msg in enumerate(history_msgs):
            per_msg_limit = (
                0
                if (history_tool_result_max_chars <= 0 or idx in verbatim_tool_indices)
                else history_tool_result_max_chars
            )
            text_buf.extend(
                _format_history_message_lines(
                    msg,
                    text_transform=text_transform,
                    max_tool_result_chars=per_msg_limit,
                )
            )
            if msg.role == "user" and msg.images:
                _flush_text()
                for img in msg.images:
                    blocks.append({"type": "image", "data": img.data_b64, "mimeType": img.mime_type})
        text_buf.append("</conversation_history>")
        text_buf.append("")

    if offload_tail:
        text_buf.append(_OFFLOADED_TAIL_TRIGGER)
        _flush_text()
        return blocks or [{"type": "text", "text": _OFFLOADED_TAIL_TRIGGER}]

    if all(m.role == "tool" for m in tail_msgs):
        for m in tail_msgs:
            for tr in m.tool_results:
                text_buf.append(_format_tool_result_line(tr, text_transform=text_transform))
        text_buf.append(_ALREADY_EXECUTED_TOOL_NOTE)
        _flush_text()
    else:
        last = tail_msgs[-1]
        if last.role == "user":
            if last.tool_results:
                for tr in last.tool_results:
                    text_buf.append(_format_tool_result_line(tr, text_transform=text_transform))
            if last.tool_results or req.trailing_tool_results:
                text_buf.append(_ALREADY_EXECUTED_TOOL_NOTE)
            if last.text:
                text_buf.append(_neutralize_gateway_frame_delimiters(_tx(last.text)))
            _flush_text()
            for img in last.images:
                blocks.append({"type": "image", "data": img.data_b64, "mimeType": img.mime_type})
        elif last.role == "system":
            if last.text:
                text_buf.append(f"[System]: {_neutralize_gateway_frame_delimiters(_tx(last.text))}")
            if req.trailing_tool_results:
                text_buf.append(_ALREADY_EXECUTED_TOOL_NOTE)
            _flush_text()
        else:
            if last.tool_calls:
                if last.text:
                    text_buf.append(_neutralize_gateway_frame_delimiters(_tx(last.text)))
                for tc in last.tool_calls:
                    text_buf.append(_format_tool_call_line(tc))
            elif last.text:
                text_buf.append(
                    "[Assistant prefill — continue seamlessly from the exact text below without repeating it]:\n"
                    + _neutralize_gateway_frame_delimiters(_tx(last.text))
                )
            else:
                text_buf.append("Continue the assistant response naturally.")
            _flush_text()

    return blocks or [{"type": "text", "text": ""}]


def _safe_nonneg_int(raw: Dict[str, Any], *keys: str) -> int:
    """Safely extract the first non-None numeric counter from a dict, rejecting bool/NaN/Inf/malformed values."""
    for key in keys:
        if key not in raw:
            continue
        val = raw.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, int):
            return max(0, val)
        if isinstance(val, float):
            return max(0, int(val)) if math.isfinite(val) else 0
        if isinstance(val, str):
            try:
                f = float(val.strip())
                return max(0, int(f)) if math.isfinite(f) else 0
            except (ValueError, OverflowError):
                return 0
        return 0
    return 0


@dataclass
class UsageStats:
    """Normalized token accounting aligned with empirical `agy acp` 1.5.21 usage semantics.

    Empirically verified on `agy acp` 1.5.21:
    - `inputTokens` is UNCACHED prompt tokens (Anthropic convention).
    - `cachedReadTokens` / `cachedWriteTokens` are separate from `inputTokens`.
    - `outputTokens` ALREADY INCLUDES `thoughtTokens` (totalTokens == inputTokens + outputTokens on uncached turns).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_read_tokens: int = 0
    cached_write_tokens: int = 0
    thought_tokens: int = 0
    # Internal-only max single-step prompt size across multi-step turns (never emitted to HTTP APIs);
    # prevents summed retries/continuations from falsely tripping long-context pricing thresholds.
    peak_prompt_tokens: int = 0

    @classmethod
    def from_acp_usage(cls, raw: Any) -> "UsageStats":
        if not isinstance(raw, dict):
            return cls()
        return cls(
            input_tokens=_safe_nonneg_int(raw, "inputTokens", "input_tokens"),
            output_tokens=_safe_nonneg_int(raw, "outputTokens", "output_tokens"),
            cached_read_tokens=_safe_nonneg_int(
                raw, "cachedReadTokens", "cache_read_input_tokens", "cache_read_tokens"
            ),
            cached_write_tokens=_safe_nonneg_int(
                raw, "cachedWriteTokens", "cache_creation_input_tokens", "cache_write_tokens"
            ),
            thought_tokens=_safe_nonneg_int(raw, "thoughtTokens", "thinking_tokens"),
        )

    @property
    def total_prompt_tokens(self) -> int:
        return self.input_tokens + self.cached_read_tokens + self.cached_write_tokens

    @property
    def total_completion_tokens(self) -> int:
        # `outputTokens` already includes `thoughtTokens` on agy acp 1.5.21; floor at thought_tokens defensively.
        return max(self.output_tokens, self.thought_tokens)

    def to_openai_dict(self) -> Dict[str, Any]:
        # OpenAI & New-API require `prompt_tokens` to be INCLUSIVE of cached tokens
        # and `completion_tokens` to be INCLUSIVE of `reasoning_tokens`.
        total_prompt = self.total_prompt_tokens
        completion = self.total_completion_tokens
        reasoning = min(self.thought_tokens, completion)
        prompt_details: Dict[str, Any] = {"cached_tokens": self.cached_read_tokens}
        if self.cached_write_tokens > 0:
            # Matches QuantumNous/new-api `PromptTokensDetails` JSON tag (`cache_creation_input_tokens`).
            prompt_details["cache_creation_input_tokens"] = self.cached_write_tokens
        return {
            "prompt_tokens": total_prompt,
            "completion_tokens": completion,
            "total_tokens": total_prompt + completion,
            "prompt_tokens_details": prompt_details,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        }

    def to_anthropic_dict(self) -> Dict[str, Any]:
        # Anthropic Messages API keeps `input_tokens` (uncached net input) separate from cache_read/cache_creation.
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.total_completion_tokens,
            "cache_read_input_tokens": self.cached_read_tokens,
            "cache_creation_input_tokens": self.cached_write_tokens,
        }

    def to_gemini_dict(self) -> Dict[str, Any]:
        # Official Gemini API & New-API semantics:
        # - `promptTokenCount` is inclusive of `cachedContentTokenCount`.
        # - `candidatesTokenCount` is visible output tokens ONLY (`thoughtsTokenCount` is reported separately so
        #   New-API's `candidatesTokenCount + thoughtsTokenCount` sum does not double-count thinking tokens).
        total_prompt = self.total_prompt_tokens
        cand_total = self.total_completion_tokens
        thought_tok = min(max(0, self.thought_tokens), cand_total)
        visible_cand = max(0, cand_total - thought_tok)
        out: Dict[str, Any] = {
            "promptTokenCount": total_prompt,
            "candidatesTokenCount": visible_cand,
            "totalTokenCount": total_prompt + cand_total,
        }
        if thought_tok > 0:
            out["thoughtsTokenCount"] = thought_tok
        if self.cached_read_tokens > 0:
            out["cachedContentTokenCount"] = self.cached_read_tokens
        return out


def estimate_tokens_from_text(text: str) -> int:
    """Calibrated C-speed fallback token estimate (~4 ASCII chars/token, ~0.75 tokens/CJK char)."""
    if not text:
        return 0
    char_len = len(text)
    utf8_len = len(text.encode("utf-8", errors="replace"))
    # UTF-8 extra bytes above char_len: +2 per 3-byte CJK char, +1 per 2-byte char, +3 per 4-byte emoji.
    non_ascii_approx = min(char_len, (utf8_len - char_len + 1) // 2)
    ascii_approx = char_len - non_ascii_approx
    est = int(math.ceil(ascii_approx / 4.0 + non_ascii_approx * 0.75))
    return max(1, est)


def estimate_request_prompt_tokens(req: CanonicalRequest) -> int:
    """Calibrated prompt-token fallback across system prompt, messages, images, and declared tool specs."""
    total = 0
    if req.system_prompt:
        total += estimate_tokens_from_text(req.system_prompt)
    for msg in req.messages:
        total += 4  # per-message role/framing overhead
        if msg.text:
            total += estimate_tokens_from_text(msg.text)
        for tc in msg.tool_calls:
            total += estimate_tokens_from_text(tc.name) + estimate_tokens_from_text(
                json.dumps(tc.arguments, ensure_ascii=False)
            )
        for tr in msg.tool_results:
            if tr.content:
                total += estimate_tokens_from_text(tr.content)
        if msg.images:
            total += 258 * len(msg.images)
    for t in (req.all_tools or req.tools):
        total += estimate_tokens_from_text(t.original_name) + estimate_tokens_from_text(t.description)
        total += estimate_tokens_from_text(json.dumps(t.input_schema, ensure_ascii=False))
    return max(1, total) if total > 0 else 0


_TOOL_ARGS_SSE_CHUNK_CHARS = 2048


def map_acp_stop_reason_openai(stop_reason: str, *, has_tool_calls: bool = False) -> str:
    if has_tool_calls:
        return "tool_calls"
    sr = (stop_reason or "").strip().lower()
    if sr in ("max_tokens", "length"):
        return "length"
    if sr in ("content_filter", "refusal"):
        return "content_filter"
    return "stop"


def map_acp_stop_reason_anthropic(stop_reason: str, *, has_tool_calls: bool = False) -> str:
    if has_tool_calls:
        return "tool_use"
    sr = (stop_reason or "").strip().lower()
    if sr in ("max_tokens", "length"):
        return "max_tokens"
    if sr in ("content_filter", "refusal"):
        return "refusal"
    return "end_turn"


def map_acp_stop_reason_gemini(stop_reason: str, *, has_tool_calls: bool = False) -> str:
    if has_tool_calls:
        return "STOP"
    sr = (stop_reason or "").strip().lower()
    if sr in ("max_tokens", "length"):
        return "MAX_TOKENS"
    if sr in ("content_filter", "refusal"):
        return "SAFETY"
    return "STOP"


def build_openai_completion_response(
    *,
    completion_id: str,
    model: str,
    text: str,
    thought: str,
    tool_calls: Sequence[ToolCallRecord],
    usage: UsageStats,
    stop_reason: str = "end_turn",
    created: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a non-streaming OpenAI ChatCompletion JSON payload."""
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": text if text or not tool_calls else None,
    }
    if thought:
        message["reasoning_content"] = thought
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": tc.call_id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ]
    finish_reason = map_acp_stop_reason_openai(stop_reason, has_tool_calls=bool(tool_calls))
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created if created is not None else int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage.to_openai_dict(),
    }


class OpenAISSEEncoder:
    """Stateful SSE encoder for `/v1/chat/completions` streaming responses."""

    def __init__(self, completion_id: str, model: str, *, include_usage: bool = False):
        self.completion_id = completion_id
        self.model = model
        self.include_usage = include_usage
        self.created = int(time.time())
        self._sent_role = False

    def _frame(self, choices: List[Dict[str, Any]], usage: Optional[Dict[str, Any]] = None) -> str:
        payload: Dict[str, Any] = {
            "id": self.completion_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        }
        if usage is not None:
            payload["usage"] = usage
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def _ensure_role(self) -> List[str]:
        if self._sent_role:
            return []
        self._sent_role = True
        return [self._frame([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])]

    def emit_thought(self, delta: str) -> List[str]:
        if not delta:
            return []
        frames = self._ensure_role()
        for offset in range(0, len(delta), _TOOL_ARGS_SSE_CHUNK_CHARS):
            frames.append(
                self._frame(
                    [
                        {
                            "index": 0,
                            "delta": {"reasoning_content": delta[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS]},
                            "finish_reason": None,
                        }
                    ]
                )
            )
        return frames

    def emit_text(self, delta: str) -> List[str]:
        if not delta:
            return []
        frames = self._ensure_role()
        for offset in range(0, len(delta), _TOOL_ARGS_SSE_CHUNK_CHARS):
            frames.append(
                self._frame(
                    [
                        {
                            "index": 0,
                            "delta": {"content": delta[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS]},
                            "finish_reason": None,
                        }
                    ]
                )
            )
        return frames

    def emit_tool_calls(self, tool_calls: Sequence[ToolCallRecord]) -> List[str]:
        if not tool_calls:
            return []
        frames = self._ensure_role()
        for idx, tc in enumerate(tool_calls):
            args_json = json.dumps(tc.arguments, ensure_ascii=False)
            first_slice = args_json[:_TOOL_ARGS_SSE_CHUNK_CHARS]
            frames.append(
                self._frame(
                    [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": idx,
                                        "id": tc.call_id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": first_slice,
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                )
            )
            # Chunk large tool-call payloads (e.g. 20-80 KB structured arguments) so no
            # downstream SSE line ever exceeds Go bufio.Scanner 64 KB default token buffer in New-API/proxies.
            for offset in range(_TOOL_ARGS_SSE_CHUNK_CHARS, len(args_json), _TOOL_ARGS_SSE_CHUNK_CHARS):
                frames.append(
                    self._frame(
                        [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": idx,
                                            "function": {
                                                "arguments": args_json[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS],
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    )
                )
        return frames

    def emit_done(self, finish_reason: str, usage: UsageStats) -> List[str]:
        frames = self._ensure_role()
        frames.append(self._frame([{"index": 0, "delta": {}, "finish_reason": finish_reason}]))
        if self.include_usage:
            frames.append(self._frame([], usage=usage.to_openai_dict()))
        frames.append("data: [DONE]\n\n")
        return frames


def build_anthropic_message_response(
    *,
    message_id: str,
    model: str,
    text: str,
    thought: str,
    tool_calls: Sequence[ToolCallRecord],
    usage: UsageStats,
    stop_reason: str = "end_turn",
) -> Dict[str, Any]:
    """Build a non-streaming Anthropic Messages API JSON payload."""
    content: List[Dict[str, Any]] = []
    if thought:
        content.append({"type": "thinking", "thinking": thought})
    if text:
        content.append({"type": "text", "text": text})
    for tc in tool_calls:
        content.append(
            {
                "type": "tool_use",
                "id": tc.call_id,
                "name": tc.name,
                "input": tc.arguments,
            }
        )
    if not content:
        content.append({"type": "text", "text": ""})
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": map_acp_stop_reason_anthropic(stop_reason, has_tool_calls=bool(tool_calls)),
        "stop_sequence": None,
        "usage": usage.to_anthropic_dict(),
    }


class AnthropicSSEEncoder:
    """Stateful SSE encoder for `/v1/messages` streaming responses with strict block indexing."""

    def __init__(self, message_id: str, model: str, *, initial_input_tokens: int = 0):
        self.message_id = message_id
        self.model = model
        self.initial_input_tokens = max(0, int(initial_input_tokens or 0))
        self._started = False
        self._next_index = 0
        self._open_block_type: Optional[str] = None
        self._open_block_index: Optional[int] = None

    @staticmethod
    def _sse(event_name: str, data: Dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def _ensure_started(self, usage: Optional[UsageStats] = None) -> List[str]:
        if self._started:
            return []
        self._started = True
        if usage is not None:
            start_usage = dict(usage.to_anthropic_dict())
            start_usage["output_tokens"] = 0
        else:
            start_usage = {
                "input_tokens": self.initial_input_tokens,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            }
        return [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": start_usage,
                    },
                },
            )
        ]

    def _close_open_block(self) -> List[str]:
        if self._open_block_index is None:
            return []
        idx = self._open_block_index
        self._open_block_index = None
        self._open_block_type = None
        return [self._sse("content_block_stop", {"type": "content_block_stop", "index": idx})]

    def emit_thought(self, delta: str) -> List[str]:
        if not delta:
            return []
        frames = self._ensure_started()
        if self._open_block_type != "thinking":
            frames.extend(self._close_open_block())
            idx = self._next_index
            self._next_index += 1
            self._open_block_type = "thinking"
            self._open_block_index = idx
            frames.append(
                self._sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}},
                )
            )
        for offset in range(0, len(delta), _TOOL_ARGS_SSE_CHUNK_CHARS):
            frames.append(
                self._sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._open_block_index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": delta[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS],
                        },
                    },
                )
            )
        return frames

    def emit_text(self, delta: str) -> List[str]:
        if not delta:
            return []
        frames = self._ensure_started()
        if self._open_block_type != "text":
            frames.extend(self._close_open_block())
            idx = self._next_index
            self._next_index += 1
            self._open_block_type = "text"
            self._open_block_index = idx
            frames.append(
                self._sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}},
                )
            )
        for offset in range(0, len(delta), _TOOL_ARGS_SSE_CHUNK_CHARS):
            frames.append(
                self._sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._open_block_index,
                        "delta": {
                            "type": "text_delta",
                            "text": delta[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS],
                        },
                    },
                )
            )
        return frames

    def emit_tool_calls(
        self, tool_calls: Sequence[ToolCallRecord], *, usage: Optional[UsageStats] = None
    ) -> List[str]:
        if not tool_calls:
            return []
        frames = self._ensure_started(usage=usage)
        frames.extend(self._close_open_block())
        for tc in tool_calls:
            idx = self._next_index
            self._next_index += 1
            frames.append(
                self._sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.call_id,
                            "name": tc.name,
                            "input": {},
                        },
                    },
                )
            )
            args_json = json.dumps(tc.arguments, ensure_ascii=False)
            if not args_json:
                args_json = "{}"
            for offset in range(0, len(args_json), _TOOL_ARGS_SSE_CHUNK_CHARS):
                frames.append(
                    self._sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args_json[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS],
                            },
                        },
                    )
                )
            frames.append(self._sse("content_block_stop", {"type": "content_block_stop", "index": idx}))
        return frames

    def emit_done(self, stop_reason: str, usage: UsageStats) -> List[str]:
        frames = self._ensure_started(usage=usage)
        frames.extend(self._close_open_block())
        frames.append(
            self._sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": usage.to_anthropic_dict(),
                },
            )
        )
        frames.append(self._sse("message_stop", {"type": "message_stop"}))
        return frames


def build_gemini_response(
    *,
    response_id: str,
    model: str,
    text: str,
    thought: str,
    tool_calls: Sequence[ToolCallRecord],
    usage: UsageStats,
    stop_reason: str = "end_turn",
) -> Dict[str, Any]:
    """Build a non-streaming Google Gemini `generateContent` JSON payload."""
    parts: List[Dict[str, Any]] = []
    if thought:
        parts.append({"text": thought, "thought": True})
    if text:
        parts.append({"text": text})
    for tc in tool_calls:
        parts.append(
            {
                "functionCall": {
                    "id": tc.call_id,
                    "name": tc.name,
                    "args": tc.arguments,
                }
            }
        )
    if not parts:
        parts.append({"text": ""})
    return {
        "responseId": response_id,
        "modelVersion": model,
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": parts,
                },
                "finishReason": map_acp_stop_reason_gemini(stop_reason, has_tool_calls=bool(tool_calls)),
                "index": 0,
            }
        ],
        "usageMetadata": usage.to_gemini_dict(),
    }


class GeminiSSEEncoder:
    """Stateful encoder for Google Gemini `streamGenerateContent` (both `?alt=sse` SSE and raw JSON array streaming)."""

    def __init__(self, response_id: str, model: str, *, sse: bool = True):
        self.response_id = response_id
        self.model = model
        self.sse = bool(sse)
        self._chunk_count = 0
        self._closed = False

    def _wrap_chunk(self, payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, ensure_ascii=False)
        if self.sse:
            self._chunk_count += 1
            return f"data: {raw}\n\n"
        if self._chunk_count == 0:
            self._chunk_count += 1
            return f"[{raw}"
        self._chunk_count += 1
        return f",\n{raw}"

    def _candidate_chunk(
        self,
        parts: List[Dict[str, Any]],
        *,
        finish_reason: Optional[str] = None,
        usage: Optional[UsageStats] = None,
    ) -> str:
        cand: Dict[str, Any] = {
            "content": {"role": "model", "parts": parts},
            "index": 0,
        }
        if finish_reason is not None:
            cand["finishReason"] = finish_reason
        payload: Dict[str, Any] = {
            "candidates": [cand],
            "modelVersion": self.model,
            "responseId": self.response_id,
        }
        if usage is not None:
            payload["usageMetadata"] = usage.to_gemini_dict()
        return self._wrap_chunk(payload)

    def emit_thought(self, delta: str) -> List[str]:
        if not delta:
            return []
        frames: List[str] = []
        for offset in range(0, len(delta), _TOOL_ARGS_SSE_CHUNK_CHARS):
            frames.append(
                self._candidate_chunk([{"text": delta[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS], "thought": True}])
            )
        return frames

    def emit_text(self, delta: str) -> List[str]:
        if not delta:
            return []
        frames: List[str] = []
        for offset in range(0, len(delta), _TOOL_ARGS_SSE_CHUNK_CHARS):
            frames.append(self._candidate_chunk([{"text": delta[offset : offset + _TOOL_ARGS_SSE_CHUNK_CHARS]}]))
        return frames

    def emit_tool_calls(self, tool_calls: Sequence[ToolCallRecord]) -> List[str]:
        if not tool_calls:
            return []
        parts = [
            {
                "functionCall": {
                    "id": tc.call_id,
                    "name": tc.name,
                    "args": tc.arguments,
                }
            }
            for tc in tool_calls
        ]
        return [self._candidate_chunk(parts)]

    def emit_done(self, finish_reason: str, usage: UsageStats) -> List[str]:
        if self._closed:
            return []
        self._closed = True
        final_chunk = self._candidate_chunk([], finish_reason=finish_reason, usage=usage)
        if self.sse:
            return [final_chunk]
        return [final_chunk, "]\n"]

    def emit_error_close(self, status_code: int, message: str, status: str) -> List[str]:
        if self._closed:
            return []
        self._closed = True
        err_chunk = self._wrap_chunk({"error": {"code": status_code, "message": message, "status": status}})
        if self.sse:
            return [err_chunk]
        return [err_chunk, "]\n"]


def format_openai_models_list(raw_models: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert ACP `availableModels` entries to OpenAI + Anthropic dual-compatible `/v1/models` payload."""
    from datetime import datetime, timezone

    now = int(time.time())
    created_iso = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    seen: set[str] = set()
    data: List[Dict[str, Any]] = []
    for item in raw_models:
        mid = str(item.get("modelId") or item.get("id") or "").strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        disp = str(item.get("name") or item.get("displayName") or mid).strip() or mid
        data.append(
            {
                "id": mid,
                "object": "model",
                "type": "model",
                "display_name": disp,
                "created": now,
                "created_at": created_iso,
                "owned_by": "google-antigravity-acp",
            }
        )
    return {
        "object": "list",
        "data": data,
        "has_more": False,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }


def format_gemini_models_list(raw_models: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert ACP `availableModels` entries to Gemini `/v1beta/models` payload."""
    seen: set[str] = set()
    models: List[Dict[str, Any]] = []
    for item in raw_models:
        mid = str(item.get("modelId") or item.get("id") or "").strip()
        if not mid or mid in seen:
            continue
        seen.add(mid)
        disp = str(item.get("name") or item.get("displayName") or mid).strip() or mid
        models.append(
            {
                "name": f"models/{mid}",
                "baseModelId": mid,
                "version": "001",
                "displayName": disp,
                "description": f"Antigravity ACP {mid}",
                "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
            }
        )
    return {"models": models}


def format_gemini_single_model(model_id: str, *, display_name: str = "") -> Dict[str, Any]:
    """Build a single Google Gemini `GET /v1beta/models/{model}` metadata object."""
    mid = (model_id or "").strip()
    if mid.lower().startswith("models/"):
        mid = mid[7:].strip()
    disp = (display_name or mid).strip() or mid
    return {
        "name": f"models/{mid}",
        "baseModelId": mid,
        "version": "001",
        "displayName": disp,
        "description": f"Antigravity ACP {mid}",
        "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"],
    }


def parse_openai_responses_request(
    body: Dict[str, Any],
    *,
    default_model: str = "gemini-4-carbon",
    default_thought_level: str = "low",
    max_image_bytes: int = 10 * 1024 * 1024,
    max_total_image_bytes: int = 20 * 1024 * 1024,
    max_images: int = 16,
    history_keep_images: int = 4,
    max_schema_nodes: int = 2000,
    max_tools: int = 128,
) -> CanonicalRequest:
    """Normalize an OpenAI Responses API (`POST /v1/responses`) JSON payload into CanonicalRequest."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")
    prev_id = body.get("previous_response_id")
    if prev_id is not None and str(prev_id).strip():
        raise ValueError(
            "Field 'previous_response_id' is not supported; pass the full stateless 'input' list "
            "(optionally with 'prompt_cache_key' for cross-turn ACP session reuse)"
        )
    conv_ref = body.get("conversation")
    if conv_ref is not None and (not isinstance(conv_ref, str) or conv_ref.strip()):
        raise ValueError("Field 'conversation' is not supported; pass the full stateless 'input' list")
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise ValueError("Field 'instructions' must be a string")
    raw_stream = body.get("stream")
    if raw_stream is not None and not isinstance(raw_stream, bool):
        raise ValueError("Field 'stream' must be a boolean")
    raw_input = body.get("input")
    if raw_input is not None and not isinstance(raw_input, (str, list)):
        raise ValueError("Field 'input' must be a string or a list of input items")
    if raw_input is None and not body.get("messages") and not (isinstance(instructions, str) and instructions.strip()):
        raise ValueError("Field 'input' is required")

    adapted: Dict[str, Any] = dict(body)
    reasoning = body.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ValueError("Field 'reasoning' must be an object")
    if isinstance(reasoning, dict) and not adapted.get("reasoning_effort"):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort.strip():
            adapted["reasoning_effort"] = effort.strip()

    text_cfg = body.get("text")
    if text_cfg is not None and not isinstance(text_cfg, dict):
        raise ValueError("Field 'text' must be an object")
    if isinstance(text_cfg, dict) and "response_format" not in adapted:
        fmt = text_cfg.get("format")
        if isinstance(fmt, dict):
            ftype = str(fmt.get("type") or "").strip().lower()
            if ftype == "json_object":
                adapted["response_format"] = {"type": "json_object"}
            elif ftype == "json_schema":
                adapted["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": str(fmt.get("name") or "response"),
                        "schema": fmt.get("schema"),
                    },
                }

    raw_tc = body.get("tool_choice")
    if isinstance(raw_tc, dict):
        tc_type = str(raw_tc.get("type") or "").strip().lower()
        tc_name = str(raw_tc.get("name") or "").strip()
        if tc_type == "function" and tc_name and not isinstance(raw_tc.get("function"), dict):
            adapted["tool_choice"] = {"type": "function", "function": {"name": tc_name}}

    return parse_openai_request(
        adapted,
        default_model=default_model,
        default_thought_level=default_thought_level,
        max_image_bytes=max_image_bytes,
        max_total_image_bytes=max_total_image_bytes,
        max_images=max_images,
        history_keep_images=history_keep_images,
        max_schema_nodes=max_schema_nodes,
        max_tools=max_tools,
    )


def _usage_to_responses_dict(usage: UsageStats) -> Dict[str, Any]:
    input_tokens = max(0, usage.total_prompt_tokens)
    output_tokens = max(0, usage.total_completion_tokens)
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {
            "cached_tokens": max(0, usage.cached_read_tokens),
        },
        "output_tokens": output_tokens,
        "output_tokens_details": {
            "reasoning_tokens": max(0, usage.thought_tokens),
        },
        "total_tokens": input_tokens + output_tokens,
    }


def _responses_envelope(
    *,
    response_id: str,
    model: str,
    created_at: int,
    status: str,
    output: List[Dict[str, Any]],
    output_text: str,
    usage: Optional[Dict[str, Any]],
    error: Optional[Dict[str, Any]] = None,
    incomplete_details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "model": model,
        "output": output,
        "output_text": output_text,
        "parallel_tool_calls": True,
        "usage": usage,
    }


def _responses_incomplete_reason(stop_reason: str, *, has_tool_calls: bool = False) -> Optional[str]:
    mapped = map_acp_stop_reason_openai(stop_reason, has_tool_calls=has_tool_calls)
    if mapped == "length":
        return "max_output_tokens"
    if mapped == "content_filter":
        return "content_filter"
    return None


def build_openai_response_object(
    *,
    response_id: str,
    model: str,
    text: str,
    thought: str = "",
    tool_calls: Sequence[ToolCallRecord] = (),
    usage: Optional[UsageStats] = None,
    stop_reason: str = "end_turn",
    created_at: Optional[int] = None,
) -> Dict[str, Any]:
    """Format a complete non-streaming OpenAI Responses API (`object: 'response'`) payload."""
    ts = int(time.time()) if created_at is None else int(created_at)
    output: List[Dict[str, Any]] = []
    if thought:
        output.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:24]}",
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": thought}],
            }
        )
    if text or (not tool_calls and not thought):
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    for tc in tool_calls:
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:24]}",
                "type": "function_call",
                "status": "completed",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": json.dumps(tc.arguments, ensure_ascii=False, separators=(",", ":")),
            }
        )
    incomplete_reason = _responses_incomplete_reason(stop_reason, has_tool_calls=bool(tool_calls))
    return _responses_envelope(
        response_id=response_id,
        model=model,
        created_at=ts,
        status="incomplete" if incomplete_reason else "completed",
        output=output,
        output_text=text,
        usage=_usage_to_responses_dict(usage or UsageStats()),
        incomplete_details={"reason": incomplete_reason} if incomplete_reason else None,
    )


class OpenAIResponsesSSEEncoder:
    """Stateful encoder emitting typed OpenAI Responses API SSE frames with monotonic `sequence_number`."""

    def __init__(self, *, response_id: str, model: str, created_at: Optional[int] = None) -> None:
        self.response_id = response_id
        self.model = model
        self.created_at = int(time.time()) if created_at is None else int(created_at)
        self._seq = 0
        self._started = False
        self._completed_items: List[Dict[str, Any]] = []
        self._reasoning_id: Optional[str] = None
        self._reasoning_index: int = -1
        self._reasoning_parts: List[str] = []
        self._msg_id: Optional[str] = None
        self._msg_index: int = -1
        self._msg_parts: List[str] = []
        self._all_text_parts: List[str] = []

    def _frame(self, event_type: str, payload: Dict[str, Any]) -> str:
        body = {"type": event_type, "sequence_number": self._seq, **payload}
        self._seq += 1
        return f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"

    def _ensure_started(self, out: List[str]) -> None:
        if self._started:
            return
        self._started = True
        env = _responses_envelope(
            response_id=self.response_id,
            model=self.model,
            created_at=self.created_at,
            status="in_progress",
            output=[],
            output_text="",
            usage=None,
        )
        out.append(self._frame("response.created", {"response": env}))
        out.append(self._frame("response.in_progress", {"response": env}))

    def _close_reasoning(self, out: List[str]) -> None:
        if self._reasoning_id is None:
            return
        full_thought = "".join(self._reasoning_parts)
        part = {"type": "summary_text", "text": full_thought}
        item = {
            "id": self._reasoning_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [part],
        }
        out.append(
            self._frame(
                "response.reasoning_summary_text.done",
                {"item_id": self._reasoning_id, "output_index": self._reasoning_index, "summary_index": 0, "text": full_thought},
            )
        )
        out.append(
            self._frame(
                "response.reasoning_summary_part.done",
                {"item_id": self._reasoning_id, "output_index": self._reasoning_index, "summary_index": 0, "part": part},
            )
        )
        out.append(self._frame("response.output_item.done", {"output_index": self._reasoning_index, "item": item}))
        self._completed_items.append(item)
        self._reasoning_id = None
        self._reasoning_index = -1
        self._reasoning_parts.clear()

    def _close_message(self, out: List[str]) -> None:
        if self._msg_id is None:
            return
        full_text = "".join(self._msg_parts)
        part = {"type": "output_text", "text": full_text, "annotations": []}
        item = {
            "id": self._msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part],
        }
        out.append(
            self._frame(
                "response.output_text.done",
                {"item_id": self._msg_id, "output_index": self._msg_index, "content_index": 0, "text": full_text, "logprobs": []},
            )
        )
        out.append(
            self._frame(
                "response.content_part.done",
                {"item_id": self._msg_id, "output_index": self._msg_index, "content_index": 0, "part": part},
            )
        )
        out.append(self._frame("response.output_item.done", {"output_index": self._msg_index, "item": item}))
        self._completed_items.append(item)
        self._msg_id = None
        self._msg_index = -1
        self._msg_parts.clear()

    def emit_thought(self, delta: str) -> List[str]:
        if not delta:
            return []
        out: List[str] = []
        self._ensure_started(out)
        self._close_message(out)
        if self._reasoning_id is None:
            self._reasoning_id = f"rs_{uuid.uuid4().hex[:24]}"
            self._reasoning_index = len(self._completed_items)
            self._reasoning_parts = []
            out.append(
                self._frame(
                    "response.output_item.added",
                    {
                        "output_index": self._reasoning_index,
                        "item": {"id": self._reasoning_id, "type": "reasoning", "status": "in_progress", "summary": []},
                    },
                )
            )
            out.append(
                self._frame(
                    "response.reasoning_summary_part.added",
                    {
                        "item_id": self._reasoning_id,
                        "output_index": self._reasoning_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": ""},
                    },
                )
            )
        self._reasoning_parts.append(delta)
        out.append(
            self._frame(
                "response.reasoning_summary_text.delta",
                {"item_id": self._reasoning_id, "output_index": self._reasoning_index, "summary_index": 0, "delta": delta},
            )
        )
        return out

    def emit_text(self, delta: str) -> List[str]:
        if not delta:
            return []
        out: List[str] = []
        self._ensure_started(out)
        self._close_reasoning(out)
        if self._msg_id is None:
            self._msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            self._msg_index = len(self._completed_items)
            self._msg_parts = []
            out.append(
                self._frame(
                    "response.output_item.added",
                    {
                        "output_index": self._msg_index,
                        "item": {
                            "id": self._msg_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        },
                    },
                )
            )
            out.append(
                self._frame(
                    "response.content_part.added",
                    {
                        "item_id": self._msg_id,
                        "output_index": self._msg_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    },
                )
            )
        self._msg_parts.append(delta)
        self._all_text_parts.append(delta)
        out.append(
            self._frame(
                "response.output_text.delta",
                {"item_id": self._msg_id, "output_index": self._msg_index, "content_index": 0, "delta": delta, "logprobs": []},
            )
        )
        return out

    def emit_tool_calls(self, tool_calls: Sequence[ToolCallRecord]) -> List[str]:
        out: List[str] = []
        self._ensure_started(out)
        self._close_reasoning(out)
        self._close_message(out)
        for tc in tool_calls:
            item_id = f"fc_{uuid.uuid4().hex[:24]}"
            idx = len(self._completed_items)
            args_json = json.dumps(tc.arguments, ensure_ascii=False, separators=(",", ":"))
            out.append(
                self._frame(
                    "response.output_item.added",
                    {
                        "output_index": idx,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": tc.call_id,
                            "name": tc.name,
                            "arguments": "",
                        },
                    },
                )
            )
            if args_json:
                out.append(
                    self._frame(
                        "response.function_call_arguments.delta",
                        {"item_id": item_id, "output_index": idx, "call_id": tc.call_id, "delta": args_json},
                    )
                )
            out.append(
                self._frame(
                    "response.function_call_arguments.done",
                    {"item_id": item_id, "output_index": idx, "call_id": tc.call_id, "name": tc.name, "arguments": args_json},
                )
            )
            done_item = {
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": args_json,
            }
            out.append(self._frame("response.output_item.done", {"output_index": idx, "item": done_item}))
            self._completed_items.append(done_item)
        return out

    def emit_done(self, usage: UsageStats, *, stop_reason: str = "end_turn", has_tool_calls: bool = False) -> List[str]:
        out: List[str] = []
        self._ensure_started(out)
        self._close_reasoning(out)
        self._close_message(out)
        incomplete_reason = _responses_incomplete_reason(stop_reason, has_tool_calls=has_tool_calls)
        status = "incomplete" if incomplete_reason else "completed"
        event_type = "response.incomplete" if incomplete_reason else "response.completed"
        env = _responses_envelope(
            response_id=self.response_id,
            model=self.model,
            created_at=self.created_at,
            status=status,
            output=list(self._completed_items),
            output_text="".join(self._all_text_parts),
            usage=_usage_to_responses_dict(usage),
            incomplete_details={"reason": incomplete_reason} if incomplete_reason else None,
        )
        out.append(self._frame(event_type, {"response": env}))
        return out

    def emit_error(self, message: str, *, code: str = "server_error") -> List[str]:
        out: List[str] = []
        self._ensure_started(out)
        self._close_reasoning(out)
        self._close_message(out)
        err_obj = {"code": code, "message": message}
        out.append(self._frame("error", {"code": code, "message": message, "param": None}))
        env = _responses_envelope(
            response_id=self.response_id,
            model=self.model,
            created_at=self.created_at,
            status="failed",
            output=list(self._completed_items),
            output_text="".join(self._all_text_parts),
            usage=None,
            error=err_obj,
        )
        out.append(self._frame("response.failed", {"response": env}))
        return out

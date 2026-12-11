"""Hot-reloadable multi-token API key store.

Allows a single gateway instance (shared account pool & stats) to issue and revoke
independent sub-keys for downstream clients without sharing the master `ACP_API_KEY`.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import pathlib
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("agw_acp.api_tokens")

_MAX_API_TOKENS = 64
_MAX_TOKEN_NAME_LEN = 80
_MIN_CUSTOM_KEY_LEN = 8
_MAX_CUSTOM_KEY_LEN = 128
_TOKEN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CUSTOM_KEY_RE = re.compile(r"^[A-Za-z0-9._~+/=-]{8,128}$")


def mask_api_key(raw_key: str) -> str:
    """Return a display-safe masked preview of an API token (always masks at least half the secret)."""
    s = raw_key or ""
    n = len(s)
    if n < 6:
        return "***"
    if s.startswith("sk-acp-") and n >= 24:
        return f"{s[:9]}...{s[-4:]}"
    if n <= 10:
        return f"{s[:2]}...{s[-2:]}"
    if n <= 19:
        return f"{s[:3]}...{s[-3:]}"
    return f"{s[:4]}...{s[-4:]}"


def _validate_token_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("令牌名称必须是字符串")
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        raise ValueError("令牌名称不能为空")
    if len(cleaned) > _MAX_TOKEN_NAME_LEN:
        raise ValueError(f"令牌名称不能超过 {_MAX_TOKEN_NAME_LEN} 字符")
    return cleaned


def _validate_custom_key(raw: Any) -> str:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    if not isinstance(raw, str):
        raise ValueError("自定义密钥必须是字符串")
    key = raw.strip()
    if len(key) < _MIN_CUSTOM_KEY_LEN or len(key) > _MAX_CUSTOM_KEY_LEN:
        raise ValueError(f"自定义密钥长度需在 {_MIN_CUSTOM_KEY_LEN}..{_MAX_CUSTOM_KEY_LEN} 字符之间")
    if not _CUSTOM_KEY_RE.fullmatch(key):
        raise ValueError("自定义密钥仅支持字母、数字及 . _ ~ + / = -（避免 URL/日志转义冲突）")
    return key


def _parse_persisted_bool(raw: Any, *, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1"):
            return True
        if low in ("false", "0"):
            return False
    return default


@dataclass(frozen=True)
class ApiTokenEntry:
    """Immutable record for one managed API sub-token."""

    token_id: str
    name: str
    key: str
    enabled: bool = True
    created_at: float = 0.0

    def to_public_dict(self, *, session_requests: int = 0) -> Dict[str, Any]:
        return {
            "token_id": self.token_id,
            "name": self.name,
            "key_masked": mask_api_key(self.key),
            "enabled": self.enabled,
            "created_at": self.created_at,
            "session_requests": session_requests,
        }

    def to_storage_dict(self) -> Dict[str, Any]:
        return {
            "token_id": self.token_id,
            "name": self.name,
            "key": self.key,
            "enabled": self.enabled,
            "created_at": self.created_at,
        }


class ApiTokenStore:
    """Thread-safe, atomically persisted store for managed API keys (`/data/api_tokens.json`)."""

    def __init__(
        self,
        *,
        master_api_key: str = "",
        panel_password: str = "",
        allow_anonymous: bool = True,
        file_path: Optional[pathlib.Path] = None,
    ) -> None:
        self._master_api_key = (master_api_key or "").strip()
        self._panel_password = (panel_password or "").strip()
        self._allow_anonymous = bool(allow_anonymous)
        self._file_path = file_path
        self._lock = threading.Lock()
        self._snapshot: Tuple[ApiTokenEntry, ...] = ()
        self._hits: Dict[str, int] = {}
        self._load_from_disk()

    def _matches_privileged_secret(self, key: str) -> bool:
        key_bytes = key.encode("utf-8")
        if self._master_api_key and hmac.compare_digest(key_bytes, self._master_api_key.encode("utf-8")):
            return True
        if self._panel_password and hmac.compare_digest(key_bytes, self._panel_password.encode("utf-8")):
            return True
        return False

    def _load_from_disk(self) -> None:
        if self._file_path is None:
            return
        try:
            if self._file_path.is_symlink() or not self._file_path.is_file():
                return
            raw = self._file_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            raw_list = parsed.get("tokens") if isinstance(parsed, dict) else parsed
            if not isinstance(raw_list, list):
                return
            loaded: List[ApiTokenEntry] = []
            seen_ids: set[str] = set()
            seen_keys: set[str] = set()
            for item in raw_list:
                if len(loaded) >= _MAX_API_TOKENS:
                    break
                if not isinstance(item, dict):
                    continue
                tid = str(item.get("token_id") or "").strip()
                if not tid or tid in seen_ids or not _TOKEN_ID_RE.fullmatch(tid):
                    continue
                try:
                    key = _validate_custom_key(item.get("key"))
                except ValueError:
                    continue
                if not key or key in seen_keys or self._matches_privileged_secret(key):
                    continue
                try:
                    name = _validate_token_name(item.get("name") or tid)
                except ValueError:
                    name = tid[:_MAX_TOKEN_NAME_LEN]
                enabled = _parse_persisted_bool(item.get("enabled", True), default=False)
                try:
                    created_at = float(item.get("created_at") or 0.0)
                except (TypeError, ValueError):
                    created_at = 0.0
                seen_ids.add(tid)
                seen_keys.add(key)
                loaded.append(
                    ApiTokenEntry(
                        token_id=tid,
                        name=name,
                        key=key,
                        enabled=enabled,
                        created_at=created_at,
                    )
                )
            self._snapshot = tuple(loaded)
        except Exception as exc:
            log.warning("Failed to load api_tokens.json (starting with empty sub-tokens): %s", exc)

    def _write_atomic(self, entries: Tuple[ApiTokenEntry, ...]) -> None:
        if self._file_path is None:
            return
        self._file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file_path.with_name(f".{self._file_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        payload = (
            json.dumps(
                {"version": 1, "tokens": [e.to_storage_dict() for e in entries]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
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

    def has_enabled_tokens(self) -> bool:
        return any(e.enabled for e in self._snapshot)

    def authenticate(self, presented: str) -> Tuple[bool, Optional[ApiTokenEntry], bool]:
        """Constant-time check against master ACP_API_KEY and all configured sub-tokens.

        Returns `(authorized, matched_sub_token_entry, is_master_key)`.
        """
        snap = self._snapshot
        master = self._master_api_key
        cand = (presented or "").strip()
        cand_bytes = cand.encode("utf-8")

        matched_master = False
        if master and cand:
            matched_master = hmac.compare_digest(cand_bytes, master.encode("utf-8"))

        matched_entry: Optional[ApiTokenEntry] = None
        matched_disabled = False
        any_enabled = False
        for entry in snap:
            if entry.enabled:
                any_enabled = True
            eq = bool(cand) and hmac.compare_digest(cand_bytes, entry.key.encode("utf-8"))
            if eq:
                if entry.enabled:
                    if matched_entry is None:
                        matched_entry = entry
                else:
                    matched_disabled = True

        if master:
            if matched_master:
                return True, None, True
            if matched_entry is not None:
                return True, matched_entry, False
            return False, None, False

        # When master `ACP_API_KEY` is unset:
        # - Explicitly disabled sub-tokens are ALWAYS rejected (even if no other sub-token is enabled).
        # - Matching enabled sub-tokens authenticate the request cleanly.
        # - Missing key is permitted ONLY on loopback (`allow_anonymous=True`); non-loopback without a master
        #   key ALWAYS fails closed (preventing silent anonymous takeover when deleting the last sub-token).
        # - Unknown non-empty keys are rejected on non-loopback or whenever any sub-token is enabled on loopback.
        if matched_disabled:
            return False, None, False
        if matched_entry is not None:
            return True, matched_entry, False
        if not cand:
            if not self._allow_anonymous:
                return False, None, False
            return True, None, True
        if any_enabled or not self._allow_anonymous:
            return False, None, False
        return True, None, True

    def record_hit(self, token_id: str) -> None:
        if not token_id:
            return
        with self._lock:
            if any(e.token_id == token_id for e in self._snapshot):
                self._hits[token_id] = self._hits.get(token_id, 0) + 1

    def list_public(self) -> List[Dict[str, Any]]:
        with self._lock:
            snap = self._snapshot
            hits = dict(self._hits)
        return [e.to_public_dict(session_requests=hits.get(e.token_id, 0)) for e in snap]

    def create_token(
        self,
        *,
        name: str,
        custom_key: str = "",
        enabled: bool = True,
    ) -> Tuple[Dict[str, Any], str]:
        clean_name = _validate_token_name(name)
        clean_key = _validate_custom_key(custom_key)
        if not isinstance(enabled, bool):
            raise ValueError("字段 enabled 必须是布尔值")

        with self._lock:
            if len(self._snapshot) >= _MAX_API_TOKENS:
                raise ValueError(f"令牌数量已达上限（最多 {_MAX_API_TOKENS} 个）")
            if not clean_key:
                # Generate high-entropy key guaranteed distinct from master/panel secrets & existing entries
                for _ in range(8):
                    gen = f"sk-acp-{secrets.token_urlsafe(24)}"
                    dup_priv = self._matches_privileged_secret(gen)
                    dup_sub = any(hmac.compare_digest(gen.encode("utf-8"), e.key.encode("utf-8")) for e in self._snapshot)
                    if not dup_priv and not dup_sub:
                        clean_key = gen
                        break
            else:
                if self._master_api_key and hmac.compare_digest(
                    clean_key.encode("utf-8"), self._master_api_key.encode("utf-8")
                ):
                    raise ValueError("自定义密钥不能与主密钥 ACP_API_KEY 相同")
                if self._panel_password and hmac.compare_digest(
                    clean_key.encode("utf-8"), self._panel_password.encode("utf-8")
                ):
                    raise ValueError("自定义密钥不能与面板管理员密码相同")
                if any(hmac.compare_digest(clean_key.encode("utf-8"), e.key.encode("utf-8")) for e in self._snapshot):
                    raise ValueError("该密钥已存在，请更换其他密钥")

            entry = ApiTokenEntry(
                token_id=f"tok-{uuid.uuid4().hex[:12]}",
                name=clean_name,
                key=clean_key,
                enabled=enabled,
                created_at=time.time(),
            )
            next_snap = self._snapshot + (entry,)
            self._write_atomic(next_snap)
            self._snapshot = next_snap
            return entry.to_public_dict(session_requests=0), clean_key

    def update_token(self, token_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("更新内容必须是 JSON 对象")
        allowed = {"name", "enabled"}
        unknown = sorted(str(k) for k in patch.keys() if k not in allowed)
        if unknown:
            raise ValueError(f"包含不支持的字段: {', '.join(unknown[:6])}")

        with self._lock:
            idx = -1
            for i, e in enumerate(self._snapshot):
                if e.token_id == token_id:
                    idx = i
                    break
            if idx == -1:
                raise KeyError(token_id)
            cur = self._snapshot[idx]
            new_name = _validate_token_name(patch["name"]) if "name" in patch else cur.name
            if "enabled" in patch:
                if not isinstance(patch["enabled"], bool):
                    raise ValueError("字段 enabled 必须是布尔值")
                new_enabled = patch["enabled"]
            else:
                new_enabled = cur.enabled
            updated = replace(cur, name=new_name, enabled=new_enabled)
            lst = list(self._snapshot)
            lst[idx] = updated
            next_snap = tuple(lst)
            self._write_atomic(next_snap)
            self._snapshot = next_snap
            return updated.to_public_dict(session_requests=self._hits.get(token_id, 0))

    def reveal_key(self, token_id: str) -> str:
        with self._lock:
            for e in self._snapshot:
                if e.token_id == token_id:
                    return e.key
        raise KeyError(token_id)

    def delete_token(self, token_id: str) -> Dict[str, Any]:
        with self._lock:
            remaining = [e for e in self._snapshot if e.token_id != token_id]
            if len(remaining) == len(self._snapshot):
                raise KeyError(token_id)
            next_snap = tuple(remaining)
            self._write_atomic(next_snap)
            self._snapshot = next_snap
            self._hits.pop(token_id, None)
            return {"deleted": True, "token_id": token_id}

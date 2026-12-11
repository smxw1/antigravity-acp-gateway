"""AGW-style panel session authentication with constant-time checks and brute-force lockout."""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import time
from typing import Dict, List, Optional, Tuple

from fastapi import Request
from fastapi.responses import JSONResponse

from .config import GatewayConfig

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_LOGIN_WINDOW_SECONDS = 60.0
_LOGIN_MAX_FAILURES = 5
_LOGIN_BASE_LOCKOUT_SECONDS = 60.0
_LOGIN_MAX_LOCKOUT_SECONDS = 900.0
_LOGIN_TRACKER_MAX_IPS = 2048
_SESSION_MAX_ENTRIES = 256


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


def extract_panel_bearer(request: Request) -> str:
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    x_token = request.headers.get("x-panel-token") or ""
    if x_token.strip():
        return x_token.strip()
    return ""


class PanelAuthManager:
    """Per-app isolated panel authentication and rate-limiting state."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config
        self.is_loopback = config.host.strip().lower() in _LOOPBACK_HOSTS
        # token_sha256 -> (expires_at_monotonic, password_sha256)
        self._sessions: Dict[str, Tuple[float, str]] = {}
        # client_ip -> (recent_fail_timestamps, locked_until_monotonic, lockout_strikes)
        self._failures: Dict[str, Tuple[List[float], float, int]] = {}

    @property
    def auth_required(self) -> bool:
        return bool(self.config.effective_panel_password)

    @property
    def disabled_unconfigured(self) -> bool:
        """Fail closed on non-loopback interfaces when neither ACP_PANEL_PASSWORD nor ACP_API_KEY is set."""
        return (not self.is_loopback) and (not self.auth_required)

    def _prune_failures(self, now: float) -> None:
        if len(self._failures) < _LOGIN_TRACKER_MAX_IPS:
            return
        expired = [
            ip
            for ip, (fails, locked_until, _) in self._failures.items()
            if locked_until <= now and (not fails or now - fails[-1] > _LOGIN_WINDOW_SECONDS)
        ]
        for ip in expired:
            self._failures.pop(ip, None)
        while len(self._failures) >= _LOGIN_TRACKER_MAX_IPS:
            oldest = min(
                self._failures,
                key=lambda ip: max(
                    self._failures[ip][1],
                    self._failures[ip][0][-1] if self._failures[ip][0] else 0.0,
                ),
            )
            self._failures.pop(oldest, None)

    def _prune_sessions(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._sessions.items() if exp <= now]
        for k in expired:
            self._sessions.pop(k, None)
        while len(self._sessions) >= _SESSION_MAX_ENTRIES:
            oldest = min(self._sessions, key=lambda k: self._sessions[k][0])
            self._sessions.pop(oldest, None)

    def check_rate_limit(self, request: Request) -> Optional[JSONResponse]:
        ip = _client_ip(request)
        now = time.monotonic()
        rec = self._failures.get(ip)
        if not rec:
            return None
        _fails, locked_until, _strikes = rec
        if locked_until > now:
            retry_after = max(1, int(math.ceil(locked_until - now)))
            return JSONResponse(
                status_code=429,
                content={"detail": f"登录失败次数过多，请在 {retry_after} 秒后重试"},
                headers={"Retry-After": str(retry_after)},
            )
        return None

    def record_failure(self, request: Request) -> None:
        ip = _client_ip(request)
        now = time.monotonic()
        self._prune_failures(now)
        fails, locked_until, strikes = self._failures.get(ip, ([], 0.0, 0))
        cutoff = now - _LOGIN_WINDOW_SECONDS
        fails = [ts for ts in fails if ts > cutoff]
        fails.append(now)
        if len(fails) >= _LOGIN_MAX_FAILURES:
            strikes += 1
            lock_dur = min(
                _LOGIN_MAX_LOCKOUT_SECONDS,
                _LOGIN_BASE_LOCKOUT_SECONDS * (2 ** min(strikes - 1, 10)),
            )
            locked_until = now + lock_dur
            fails = []
        self._failures[ip] = (fails, locked_until, strikes)

    def clear_failures(self, request: Request) -> None:
        self._failures.pop(_client_ip(request), None)

    def verify_password(self, presented: str) -> bool:
        expected = self.config.effective_panel_password
        if not expected:
            return self.is_loopback
        return hmac.compare_digest(str(presented or "").encode("utf-8"), expected.encode("utf-8"))

    def issue_session(self) -> Tuple[str, int]:
        now = time.monotonic()
        self._prune_sessions(now)
        raw_token = f"agwsess_{secrets.token_urlsafe(32)}"
        ttl = int(self.config.panel_session_ttl)
        pwd_hash = _sha256_hex(self.config.effective_panel_password)
        self._sessions[_sha256_hex(raw_token)] = (now + ttl, pwd_hash)
        return raw_token, ttl

    def revoke_session(self, presented: str) -> None:
        if presented:
            self._sessions.pop(_sha256_hex(presented), None)

    def _check_session_token(self, presented: str, expected: str) -> bool:
        now = time.monotonic()
        tok_hash = _sha256_hex(presented)
        sess = self._sessions.get(tok_hash)
        if sess is not None:
            expires_at, bound_pwd_hash = sess
            if expires_at > now and hmac.compare_digest(bound_pwd_hash, _sha256_hex(expected)):
                return True
            self._sessions.pop(tok_hash, None)
        return False

    def validate_token(self, presented: str) -> bool:
        if self.disabled_unconfigured:
            return False
        expected = self.config.effective_panel_password
        if not expected:
            return self.is_loopback
        if not presented:
            return False
        if self._check_session_token(presented, expected):
            return True
        if self.config.panel_allow_direct_password and hmac.compare_digest(
            presented.encode("utf-8"), expected.encode("utf-8")
        ):
            return True
        return False

    def authenticate_presented(self, request: Request, presented: str) -> Tuple[bool, Optional[JSONResponse]]:
        """Validate bearer token with lockout enforcement on direct-password attempts."""
        if self.disabled_unconfigured:
            return False, None
        expected = self.config.effective_panel_password
        if not expected:
            return self.is_loopback, None
        if not presented:
            return False, None
        if self._check_session_token(presented, expected):
            return True, None
        if self.config.panel_allow_direct_password:
            # Expired or password-rotated gateway session tokens must not trigger direct-password IP lockouts.
            if presented.startswith("agwsess_"):
                return False, None
            rate_err = self.check_rate_limit(request)
            if rate_err is not None:
                return False, rate_err
            if hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
                self.clear_failures(request)
                return True, None
            self.record_failure(request)
            return False, None
        return False, None

    def require_auth(self, request: Request) -> Optional[JSONResponse]:
        if self.disabled_unconfigured:
            return JSONResponse(
                status_code=503,
                content={
                    "detail": (
                        "控制面板在非回环监听模式下默认锁定：请先配置 ACP_PANEL_PASSWORD 或 ACP_API_KEY 后重启网关。"
                    )
                },
            )
        if not self.auth_required:
            return None
        presented = extract_panel_bearer(request)
        ok, err_resp = self.authenticate_presented(request, presented)
        if err_resp is not None:
            return err_resp
        if not ok:
            return JSONResponse(
                status_code=401,
                content={"detail": "会话无效或已过期，请重新登录"},
            )
        return None

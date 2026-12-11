"""Background 3-day automatic cleanup for stale agy trajectories and worker logs."""

from __future__ import annotations

import asyncio
import logging
import os
import pathlib
import shutil
import stat
import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Set, Tuple

from .config import GatewayConfig

log = logging.getLogger("agw_acp.cleanup")

_TRUNCATE_TAIL_BYTES = 2 * 1024 * 1024  # Keep the latest 2 MB when truncating oversized main logs


@dataclass(frozen=True)
class CleanupReport:
    removed_brain_dirs: int = 0
    removed_conversation_files: int = 0
    removed_worker_logs: int = 0
    truncated_main_logs: int = 0
    freed_bytes: int = 0


def _dir_size_bytes(path: pathlib.Path) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path, followlinks=False):
            for fname in files:
                fpath = pathlib.Path(root) / fname
                try:
                    if not fpath.is_symlink():
                        total += fpath.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _latest_brain_mtime(brain_dir: pathlib.Path) -> float:
    try:
        best = brain_dir.stat().st_mtime
    except OSError:
        return time.time()
    for rel in (
        ".system_generated/logs/transcript.jsonl",
        ".system_generated/logs/transcript_full.jsonl",
    ):
        cand = brain_dir / rel
        try:
            if not cand.is_symlink() and cand.is_file():
                mt = cand.stat().st_mtime
                if mt > best:
                    best = mt
        except OSError:
            pass
    return best


def _extract_session_id_from_conv_file(filename: str) -> str:
    """Strip .db / .db-wal / .db-shm / .pb suffixes to recover the session UUID."""
    for suffix in (".db-wal", ".db-shm", ".db-journal", ".db", ".pb"):
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return filename


def _is_safe_real_dir(path: pathlib.Path, *, stop_at: Optional[pathlib.Path] = None) -> bool:
    """Return True iff `path` exists as a directory and neither it nor intermediate parts down from `stop_at` are symlinks."""
    try:
        if path.is_symlink() or not path.is_dir():
            return False
        if stop_at is not None:
            cur = path
            while True:
                if cur.is_symlink():
                    return False
                if cur == stop_at or cur.parent == cur:
                    break
                cur = cur.parent
        return True
    except OSError:
        return False


def _truncate_log_keep_tail(path: pathlib.Path, *, max_bytes: int, min_idle_seconds: float = 0.0, now_ts: Optional[float] = None) -> int:
    """Safely truncate an oversized idle log file in-place using O_NOFOLLOW (when supported) and post-open fstat."""
    try:
        if path.is_symlink():
            return 0
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(str(path), flags)
        try:
            fh = os.fdopen(fd, "r+b")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                return 0
            size = st.st_size
            if size <= max_bytes:
                return 0
            if min_idle_seconds > 0:
                ref_now = time.time() if now_ts is None else now_ts
                if (ref_now - st.st_mtime) < min_idle_seconds:
                    return 0
            keep = min(_TRUNCATE_TAIL_BYTES, max(65536, max_bytes // 4))
            fh.seek(max(0, size - keep))
            # Bound read bytes in case an external writer appends concurrently right after fstat.
            tail = fh.read(keep * 2)
            nl = tail.find(b"\n")
            if nl != -1 and nl + 1 < len(tail):
                tail = tail[nl + 1 :]
            fh.seek(0)
            fh.write(tail)
            fh.truncate()
        return max(0, size - len(tail))
    except OSError:
        return 0


def _collect_cleanup_targets(config: GatewayConfig) -> List[Tuple[pathlib.Path, pathlib.Path]]:
    """Collect `(gemini_dir, logs_dir)` pairs for the default slot (including custom ACP_GEMINI_DIR) and every managed account."""
    targets: List[Tuple[pathlib.Path, pathlib.Path]] = []
    seen_gemini: Set[pathlib.Path] = set()

    def _add(gdir: pathlib.Path, ldir: pathlib.Path) -> None:
        if gdir.is_symlink() or ldir.is_symlink():
            return
        try:
            rg = gdir.resolve()
        except OSError:
            return
        if rg in seen_gemini:
            return
        seen_gemini.add(rg)
        targets.append((gdir, ldir))

    # Default slot (respects explicit ACP_GEMINI_DIR override)
    raw_default_gemini = config.gemini_dir if config.gemini_dir is not None else (config.data_dir / "gemini_clean")
    _add(raw_default_gemini, config.data_dir / "logs")

    raw_accts_dir = config.data_dir / "accounts"
    if _is_safe_real_dir(raw_accts_dir):
        try:
            for entry in raw_accts_dir.iterdir():
                if not entry.is_symlink() and entry.is_dir() and not entry.name.startswith(".deleting_"):
                    _add(entry / "gemini_clean", entry / "logs")
        except OSError:
            pass
    return targets


def run_storage_cleanup(
    config: GatewayConfig,
    *,
    active_session_ids: Iterable[str] = (),
    live_log_paths: Iterable[pathlib.Path] = (),
    now_ts: Optional[float] = None,
) -> CleanupReport:
    """Delete stale agy trajectories and rotated worker logs older than `cleanup_retention_days`.

    Strictly preserves active sessions, live daemon log files (preventing Linux non-O_APPEND sparse holes),
    auth/home tokens, `accounts.json`, `stats.json`, and `mcp_config.json`.
    """
    retention_days = float(config.cleanup_retention_days)
    if retention_days <= 0:
        return CleanupReport()

    now = time.time() if now_ts is None else float(now_ts)
    cutoff = now - (retention_days * 86400.0)
    active_set = {s for s in active_session_ids if s}
    live_logs_resolved: Set[pathlib.Path] = set()
    for lp in live_log_paths:
        try:
            live_logs_resolved.add(pathlib.Path(lp).resolve())
        except OSError:
            pass
    max_log_bytes = max(1024 * 1024, int(config.cleanup_max_log_bytes))

    removed_brain = 0
    removed_conv = 0
    removed_logs = 0
    truncated_logs = 0
    freed = 0

    for gemini_dir, logs_dir in _collect_cleanup_targets(config):
        cli_dir = gemini_dir / "antigravity-cli"

        # 1) Index brain/<session_id> directories and grouped conversations/<session_id>.* files together so
        # SQLite WAL siblings (.db / .db-wal / .db-shm / .db-journal) and brain artifacts are never split mid-life.
        brain_root = cli_dir / "brain"
        brain_entries: dict[str, tuple[pathlib.Path, float]] = {}
        if _is_safe_real_dir(brain_root, stop_at=gemini_dir):
            try:
                for entry in list(brain_root.iterdir()):
                    if entry.is_symlink() or not entry.is_dir():
                        continue
                    brain_entries[entry.name] = (entry, _latest_brain_mtime(entry))
            except OSError:
                pass

        conv_root = cli_dir / "conversations"
        conv_groups: dict[str, list[tuple[pathlib.Path, os.stat_result]]] = {}
        conv_group_mtime: dict[str, float] = {}
        if _is_safe_real_dir(conv_root, stop_at=gemini_dir):
            try:
                for entry in list(conv_root.iterdir()):
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    sid = _extract_session_id_from_conv_file(entry.name) or entry.name
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    conv_groups.setdefault(sid, []).append((entry, st))
                    prev_mt = conv_group_mtime.get(sid)
                    if prev_mt is None or st.st_mtime > prev_mt:
                        conv_group_mtime[sid] = st.st_mtime
            except OSError:
                pass

        for sid, (entry, b_mtime) in brain_entries.items():
            if sid in active_set:
                continue
            group_mt = max(b_mtime, conv_group_mtime.get(sid, b_mtime))
            if group_mt < cutoff:
                sz = _dir_size_bytes(entry)
                try:
                    shutil.rmtree(entry, ignore_errors=False)
                    removed_brain += 1
                    freed += sz
                except OSError:
                    pass

        for sid, members in conv_groups.items():
            if sid in active_set:
                continue
            c_mtime = conv_group_mtime[sid]
            b_pair = brain_entries.get(sid)
            group_mt = max(c_mtime, b_pair[1]) if b_pair is not None else c_mtime
            if group_mt < cutoff:
                for entry, st in members:
                    try:
                        entry.unlink()
                        removed_conv += 1
                        freed += st.st_size
                    except OSError:
                        pass

        # 3) Clean stale worker logs (`acp_tools.log.<pid>` etc.) & cap main log files in-place
        if _is_safe_real_dir(logs_dir):
            try:
                for entry in list(logs_dir.iterdir()):
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    name = entry.name
                    if name in ("acp_chat.log", "acp_tools.log"):
                        try:
                            if entry.resolve() in live_logs_resolved:
                                continue
                        except OSError:
                            continue
                        saved = _truncate_log_keep_tail(
                            entry,
                            max_bytes=max_log_bytes,
                            min_idle_seconds=60.0,
                            now_ts=now,
                        )
                        if saved > 0:
                            truncated_logs += 1
                            freed += saved
                        continue
                    if name.startswith("acp_tools.log.") or name.startswith("acp_chat.log.") or name.endswith(".log"):
                        try:
                            st = entry.stat()
                            if st.st_mtime < cutoff:
                                entry.unlink()
                                removed_logs += 1
                                freed += st.st_size
                        except OSError:
                            pass
            except OSError:
                pass

    return CleanupReport(
        removed_brain_dirs=removed_brain,
        removed_conversation_files=removed_conv,
        removed_worker_logs=removed_logs,
        truncated_main_logs=truncated_logs,
        freed_bytes=freed,
    )


class StorageCleanupScheduler:
    """Periodic non-blocking background scheduler invoking `run_storage_cleanup` via worker thread."""

    def __init__(
        self,
        config: GatewayConfig,
        active_sessions_fn: Callable[[], Iterable[str]],
        *,
        live_log_paths_fn: Optional[Callable[[], Iterable[pathlib.Path]]] = None,
        initial_delay_seconds: float = 30.0,
    ) -> None:
        self._config = config
        self._active_sessions_fn = active_sessions_fn
        self._live_log_paths_fn = live_log_paths_fn
        self._initial_delay = max(0.0, float(initial_delay_seconds))
        self._stop_event: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        if self._config.cleanup_retention_days <= 0 or self._task is not None:
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="acp-storage-cleanup")

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=10.0)
            except asyncio.TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except (asyncio.CancelledError, Exception):
                    pass
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self) -> None:
        stop_ev = self._stop_event
        assert stop_ev is not None
        delay = self._initial_delay
        try:
            while True:
                if delay > 0:
                    try:
                        await asyncio.wait_for(stop_ev.wait(), timeout=delay)
                        break
                    except asyncio.TimeoutError:
                        pass
                try:
                    active_sids = tuple(self._active_sessions_fn())
                    live_logs = tuple(self._live_log_paths_fn()) if self._live_log_paths_fn is not None else ()
                    rep = await asyncio.to_thread(
                        run_storage_cleanup,
                        self._config,
                        active_session_ids=active_sids,
                        live_log_paths=live_logs,
                    )
                    if (
                        rep.removed_brain_dirs
                        or rep.removed_conversation_files
                        or rep.removed_worker_logs
                        or rep.truncated_main_logs
                    ):
                        log.info(
                            "Storage cleanup (retention=%.1fd): removed %d brain dirs, %d conv files, %d old logs, truncated %d main logs (freed %.2f MiB)",
                            self._config.cleanup_retention_days,
                            rep.removed_brain_dirs,
                            rep.removed_conversation_files,
                            rep.removed_worker_logs,
                            rep.truncated_main_logs,
                            rep.freed_bytes / (1024 * 1024),
                        )
                except Exception as exc:
                    log.warning("Background storage cleanup failed: %s", exc)
                delay = max(60.0, float(self._config.cleanup_interval_seconds))
        except asyncio.CancelledError:
            raise
